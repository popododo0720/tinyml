open Core

let rec dot_arr (x : float iarray) xoff (w : float iarray) woff ~cols ~j ~k ~inner
    (local_ acc : float#) =
  if k >= inner then acc
  else
    let local_ a = Float_u.of_float (Iarray.get x (xoff + k)) in
    let local_ b = Float_u.of_float (Iarray.get w (woff + k * cols + j)) in
    dot_arr x xoff w woff ~cols ~j ~k:(k + 1) ~inner Float_u.(acc + (a * b))

let forward_row ~x ~xoff ~w1 ~w2 ~b1 ~b2 ~n ~hidden =
  let h = Array.create ~len:hidden 0. in
  for j = 0 to hidden - 1 do
    let local_ s = dot_arr x xoff w1 0 ~cols:hidden ~j ~k:0 ~inner:n (Float_u.of_float 0.) in
    let local_ b = Float_u.of_float (Iarray.get b1 j) in
    let local_ v = Float_u.add s b in
    h.(j) <- Float.max (Float_u.to_float v) 0.
  done;
  let rec dot_h k (local_ acc : float#) =
    if k >= hidden then acc
    else
      let local_ a = Float_u.of_float h.(k) in
      let local_ b = Float_u.of_float (Iarray.get w2 k) in
      dot_h (k + 1) Float_u.(acc + (a * b))
  in
  let local_ s = dot_h 0 (Float_u.of_float 0.) in
  let local_ b = Float_u.of_float (Iarray.get b2 0) in
  Float.max (Float_u.to_float (Float_u.add s b)) 0.

let batch ~(parallel : Parallel.t @ local) ~batch_in ~w1 ~w2 ~b1 ~b2 ~batch ~n ~hidden =
  let seq =
    Parallel.Sequence.init batch ~f:(fun _ i ->
      forward_row ~x:batch_in ~xoff:(i * n) ~w1 ~w2 ~b1 ~b2 ~n ~hidden)
  in
  let out = Parallel.Sequence.to_list parallel seq in
  out
