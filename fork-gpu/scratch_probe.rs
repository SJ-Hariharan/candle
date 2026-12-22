// Not part of the upstream change: GPU probe used to validate it.
// race  <threads> <per-thread|shared-stream> <rows> <dtype> <iters>   -> mismatching calls / total, max |diff|
// bench <rows> <dtype> <n> <calls-per-sync> <reps>                    -> us per call, best and median
use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{Device, Module, Result, Tensor};
use std::time::Instant;

fn dtype(s: &str) -> GgmlDType {
    match s {
        "q8_0" => GgmlDType::Q8_0,
        "q4_k" => GgmlDType::Q4K,
        "q6_k" => GgmlDType::Q6K,
        "f16" => GgmlDType::F16,
        _ => panic!("dtype {s}"),
    }
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let num = |i: usize| a[i].parse::<usize>().unwrap();
    match a[0].as_str() {
        "race" => {
            let (threads, rows, iters) = (num(1), num(3), num(5));
            let device = if a[2] == "per-thread" {
                Device::new_cuda(0)?
            } else {
                Device::new_cuda_with_stream(0)?
            };
            let n = 2048;
            let w = Tensor::randn(0f32, 1f32, (n, n), &Device::Cpu)?;
            let m = QMatMul::from_qtensor(QTensor::quantize_onto(&w, dtype(&a[4]), &device)?)?;
            let mut cases = vec![];
            for _ in 0..threads {
                let xs = Tensor::randn(0f32, 1f32, (rows, n), &device)?;
                let want = m.forward(&xs)?.flatten_all()?.to_vec1::<f32>()?;
                cases.push((xs, want));
            }
            device.synchronize()?;
            let out: Vec<(usize, usize, f32, usize)> = std::thread::scope(|s| {
                let hs: Vec<_> = cases
                    .iter()
                    .map(|(xs, want)| {
                        let m = &m;
                        s.spawn(move || {
                            let (mut bad, mut total, mut max, mut nan) = (0, 0, 0f32, 0);
                            for _ in 0..iters {
                                let ys: Vec<_> = (0..20).map(|_| m.forward(xs).unwrap()).collect();
                                for y in ys {
                                    let y = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                                    total += 1;
                                    if &y != want {
                                        bad += 1;
                                        for (p, q) in y.iter().zip(want) {
                                            if p.is_nan() {
                                                nan += 1
                                            } else {
                                                max = max.max((p - q).abs())
                                            }
                                        }
                                    }
                                }
                            }
                            (bad, total, max, nan)
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let bad: usize = out.iter().map(|o| o.0).sum();
            let total: usize = out.iter().map(|o| o.1).sum();
            let max = out.iter().map(|o| o.2).fold(0f32, f32::max);
            let nan: usize = out.iter().map(|o| o.3).sum();
            let scale = cases[0].1.iter().fold(0f32, |m, v| m.max(v.abs()));
            println!("RACE {} mismatched {bad}/{total} max_abs_diff {max:.3} nan {nan} (max |y| {scale:.1})", a[1..].join(" "));
        }
        "bench" => {
            let (rows, n, calls, reps) = (num(1), num(3), num(4), num(5));
            let device = Device::new_cuda(0)?;
            let w = Tensor::randn(0f32, 1f32, (n, n), &Device::Cpu)?;
            let m = QMatMul::from_qtensor(QTensor::quantize_onto(&w, dtype(&a[2]), &device)?)?;
            let xs = Tensor::randn(0f32, 1f32, (rows, n), &device)?;
            let step = || -> Result<()> {
                let mut last = None;
                for _ in 0..calls {
                    last = Some(m.forward(&xs)?);
                }
                // One small readback per step, as in a decode loop.
                last.unwrap()
                    .narrow(0, 0, 1)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                Ok(())
            };
            for _ in 0..5 {
                step()?
            }
            let mut t: Vec<f64> = (0..reps)
                .map(|_| {
                    let s = Instant::now();
                    step().unwrap();
                    s.elapsed().as_secs_f64() * 1e6 / calls as f64
                })
                .collect();
            t.sort_by(f64::total_cmp);
            println!(
                "BENCH {} us/call min {:.2} median {:.2}",
                a[1..].join(" "),
                t[0],
                t[t.len() / 2]
            );
        }
        _ => panic!("mode"),
    }
    Ok(())
}
