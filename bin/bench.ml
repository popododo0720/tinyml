open Core
module T = Tinyml.Tensor

let () =
  let n = 64 in
  let x = T.of_array ~rows:1 ~cols:n (Array.create ~len:n 1.) in
  let w1 = T.of_array ~rows:n ~cols:n (Array.create ~len:(n * n) 0.1) in
  let b1 = T.of_array ~rows:1 ~cols:n (Array.create ~len:n 0.) in
  let w2 = T.of_array ~rows:n ~cols:1 (Array.create ~len:n 0.1) in
  let b2 = T.of_array ~rows:1 ~cols:1 [| 0. |] in
  let bench name run =
    ignore (run ());
    let iters = 1000 in
    let before = Gc.allocated_bytes () in
    let t0 = Time_float.now () in
    for _ = 1 to iters do ignore (run ()) done;
    let t1 = Time_float.now () in
    let after = Gc.allocated_bytes () in
    printf "%s: %.1f KB/call, %.1f us/call\n" name
      ((after -. before) /. float iters /. 1024.)
      (Time_float.diff t1 t0 |> Time_float.Span.to_us |> fun x -> x /. float iters)
  in
  bench "current " (fun () -> Tinyml.Model.mlp ~w1 ~b1 ~w2 ~b2 x);
  bench "fused   " (fun () -> Tinyml.Model.mlp_fast ~w1 ~b1 ~w2 ~b2 x);
  bench "fused_u " (fun () -> Tinyml.Model.mlp_fast_u ~w1 ~b1 ~w2 ~b2 x)
