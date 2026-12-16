open Core

type t = {
  rows : int;
  cols : int;
  data : float array;
}

let of_array ~rows ~cols data = { rows; cols; data }

let get t ~r ~c = t.data.(r * t.cols + c)

let matmul a b =
 if a.cols <> b.rows then failwith "matmul: shape mismatch";
 let rows = a.rows in
 let inner = a.cols in
 let cols = b.cols in
 let out = Array.create ~len:(rows * cols) 0. in
 for i = 0 to rows - 1 do
   for j = 0 to cols - 1 do
     let sum = ref 0. in
     for k = 0 to inner - 1 do
       sum := !sum +. a.data.(i * inner + k) *. b.data.(k * cols + j)
     done;
     out.(i * cols + j) <- !sum
   done
 done;
 { rows; cols; data = out }

let relu t = { t with data = Array.map t.data ~f:(fun x -> Float.max x 0.) }

let add_bias t bias =
  if t.cols <> bias.cols then failwith "add_bias: shape mismatch";
  let out = Array.create ~len:(t.rows * t.cols) 0. in
  for i = 0 to t.rows - 1 do
    for j = 0 to t.cols - 1 do
      out.(i * t.cols + j) <- t.data.(i * t.cols + j) +. bias.data.(j)
    done
  done;
  { t with data = out }

let linear ~x ~w ~bias =
  add_bias (matmul x w) bias

let linear_relu ~x ~w ~bias =
  if x.cols <> w.rows then failwith "linear_relu: shape mismatch";
  if w.cols <> bias.cols then failwith "linear_relu: bias mismatch";
  let rows = x.rows and inner = x.cols and cols = w.cols in
  let out = Array.create ~len:(rows * cols) 0. in
  for i = 0 to rows - 1 do
    for j = 0 to cols - 1 do
      let sum = ref 0. in
      for k = 0 to inner - 1 do
        sum := !sum +. x.data.(i * inner + k) *. w.data.(k * cols + j)
      done;
      let v = !sum +. bias.data.(j) in
      out.(i * cols + j) <- Float.max v 0.
    done
  done;
  { rows; cols; data = out }

let rec dot_u x w i j k inner cols (local_ acc : float#) =
  if k >= inner then acc
  else
    let local_ a = Float_u.of_float x.data.(i * inner + k) in
    let local_ b = Float_u.of_float w.data.(k * cols + j) in
    dot_u x w i j (k + 1) inner cols Float_u.(acc + (a * b))

let linear_relu_u ~x ~w ~bias =
  let rows = x.rows and inner = x.cols and cols = w.cols in
  let out = Array.create ~len:(rows * cols) 0. in
  for i = 0 to rows - 1 do
    for j = 0 to cols - 1 do
      let local_ s = dot_u x w i j 0 inner cols (Float_u.of_float 0.) in
      let local_ b = Float_u.of_float bias.data.(j) in
      let local_ v = Float_u.add s b in
      out.(i * cols + j) <- Float.max (Float_u.to_float v) 0.
    done
  done;
  { rows; cols; data = out }

let get_opt t ~r ~c =
  if r < 0 || r >= t.rows || c < 0 || c >= t.cols then None
  else Some t.data.(r * t.cols + c)

let linear_relu_r ~x ~w ~bias =
  if x.cols <> w.rows then Error "linear_relu: x.cols <> w.rows"
  else if w.cols <> bias.cols then Error "linear_relu: w.cols <> bias.cols"
  else Ok (linear_relu ~x ~w ~bias)
