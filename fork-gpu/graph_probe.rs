// Not part of the upstream change: quantized matmul inside a captured CUDA graph.
// graph <rows> <dtype> <plain|grow>
//   plain: capture one matmul, change the input in place, replay, compare with a direct call.
//   grow : same, but run a larger matmul between capture and replay (grows a shared workspace),
//          and put a tensor of zeros in memory released meanwhile; the replay must not touch it.
use candle_core::cuda_backend::cudarc::driver::sys;
use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{DType, Device, Module, Result, Tensor};

fn matmul(n: usize, dtype: GgmlDType, dev: &Device) -> Result<QMatMul> {
    let w = Tensor::randn(0f32, 1f32, (n, n), &Device::Cpu)?;
    QMatMul::from_qtensor(QTensor::quantize_onto(&w, dtype, dev)?)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let rows: usize = a[0].parse().unwrap();
    let dtype = match a[1].as_str() {
        "q8_0" => GgmlDType::Q8_0,
        "q4_k" => GgmlDType::Q4K,
        _ => panic!("dtype"),
    };
    let grow = a[2] == "grow";
    let n = 2048;
    let device = Device::new_cuda(0)?;
    let cuda = device.as_cuda_device()?;
    let stream = cuda.cuda_stream();
    let m = matmul(n, dtype, &device)?;
    let big = matmul(2 * n, dtype, &device)?;
    let xs = Tensor::randn(0f32, 1f32, (rows, n), &device)?;
    let out = Tensor::zeros((rows, n), DType::F32, &device)?;
    let _guard = cuda.enable_cuda_graph_htod_cache();
    let step = || -> Result<()> { out.slice_set(&m.forward(&xs)?, 0, 0) };
    step()?;
    device.synchronize()?;
    let w = |e| candle_core::Error::msg(format!("{e:?}"));
    stream
        .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .map_err(w)?;
    let captured = step();
    let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0)).map_err(w);
    captured?;
    let graph = graph?.expect("empty graph");
    let (mut bad, mut victim_bad) = (0, 0);
    let iters = 50;
    for _ in 0..iters {
        let victims = if grow {
            let rows = if rows <= 8 { 8 } else { 2 * rows };
            big.forward(&Tensor::randn(0f32, 1f32, (rows, 2 * n), &device)?)?;
            device.synchronize()?;
            (0..64)
                .map(|_| Tensor::zeros((64, 1024), DType::F32, &device))
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![]
        };
        xs.slice_set(&Tensor::randn(0f32, 1f32, (rows, n), &device)?, 0, 0)?;
        graph.launch().map_err(w)?;
        device.synchronize()?;
        let got = out.copy()?;
        let want = m.forward(&xs)?;
        let diff = (got - want)?.abs()?.max_all()?;
        bad += usize::from(read(&diff)? != 0.);
        for v in &victims {
            victim_bad += usize::from(read(&v.abs()?.max_all()?)? != 0.);
        }
    }
    println!("GRAPH {} replay mismatched {bad}/{iters}, foreign tensors overwritten {victim_bad}", a.join(" "));
    Ok(())
}

fn read(t: &Tensor) -> Result<f32> {
    t.to_scalar::<f32>()
}
