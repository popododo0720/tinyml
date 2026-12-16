open Core
module T = Tinyml.Tensor

let () =
  let n = 64 and hidden = 64 and batch = 256 in
  let x = T.of_array ~rows:batch ~cols:n (Array.create ~len:(batch * n) 1.) in
  let w1 = T.of_array ~rows:n ~cols:hidden (Array.create ~len:(n * hidden) 0.1) in
  let b1 = T.of_array ~rows:1 ~cols:hidden (Array.create ~len:hidden 0.) in
  let w2 = T.of_array ~rows:hidden ~cols:1 (Array.create ~len:hidden 0.1) in
  let b2 = T.of_array ~rows:1 ~cols:1 [| 0. |] in
  let to_i t = Iarray.of_array t.Tinyml.Tensor.data in
  let batch_in = to_i x and iw1 = to_i w1 and iw2 = to_i w2 and ib1 = to_i b1 and ib2 = to_i b2 in
  Parallel_scheduler.with_parallel ~max_workers:8 (fun parallel ->
    let t0 = Time_float.now () in
    let out =
      Tinyml.Par.batch ~parallel ~batch_in ~w1:iw1 ~w2:iw2 ~b1:ib1 ~b2:ib2 ~batch ~n ~hidden
    in
    let t1 = Time_float.now () in
    printf "batch=%d first=%g time=%.1f ms\n" batch (List.hd_exn out)
      (Time_float.diff t1 t0 |> Time_float.Span.to_ms))
