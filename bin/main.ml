open Core

let t = Tinyml.Tensor.of_array ~rows:2 ~cols:3 [| 1.; 2.; 3.; 4.; 5.; 6. |]

let () =
 printf "(%d,%d) = %g\n" 0 0 (Tinyml.Tensor.get t ~r:0 ~c:0);
 printf "(%d,%d) = %g\n" 0 1 (Tinyml.Tensor.get t ~r:0 ~c:1);
 printf "(%d,%d) = %g\n" 1 0 (Tinyml.Tensor.get t ~r:1 ~c:0);
 printf "(%d,%d) = %g\n" 1 2 (Tinyml.Tensor.get t ~r:1 ~c:2)

let a = Tinyml.Tensor.of_array ~rows:2 ~cols:2 [| 1.; 2.; 3.; 4. |]
let b = Tinyml.Tensor.of_array ~rows:2 ~cols:2 [| 5.; 6.; 7.; 8. |]

let c = Tinyml.Tensor.matmul a b

let () =
 for i = 0 to c.rows - 1 do
   for j = 0 to c.cols - 1 do
     printf "%g " (Tinyml.Tensor.get c ~r:i ~c:j)
   done;
   printf "\n"
 done

let () =
  let x = Tinyml.Tensor.of_array ~rows:2 ~cols:3 [| 1.; 2.; 3.; 4.; 5.; 6. |] in
  let bias = Tinyml.Tensor.of_array ~rows:1 ~cols:3 [| 10.; 20.; 30. |] in
  let y = Tinyml.Tensor.add_bias x bias in
  for i = 0 to y.rows - 1 do
    for j = 0 to y.cols - 1 do
      printf "%g " (Tinyml.Tensor.get y ~r:i ~c:j)
    done;
    printf "\n"
  done

let () =
  let x = Tinyml.Tensor.of_array ~rows:1 ~cols:2 [| 1.; -2. |] in
  let w1 = Tinyml.Tensor.of_array ~rows:2 ~cols:3
      [| 0.5; -0.5; 1.; 1.; 0.5; -1. |] in
  let b1 = Tinyml.Tensor.of_array ~rows:1 ~cols:3 [| 0.; 0.; 1. |] in
  let w2 = Tinyml.Tensor.of_array ~rows:3 ~cols:2
      [| 1.; 1.; 0.5; -0.5; 1.; 0. |] in
  let b2 = Tinyml.Tensor.of_array ~rows:1 ~cols:2 [| 0.; 0. |] in
  let y = Tinyml.Model.mlp ~w1 ~b1 ~w2 ~b2 x in
  printf "y = (%g, %g)\n"
    (Tinyml.Tensor.get y ~r:0 ~c:0)
    (Tinyml.Tensor.get y ~r:0 ~c:1)

let () =
  let t = Tinyml.Tensor.of_array ~rows:2 ~cols:3 [| 1.; 2.; 3.; 4.; 5.; 6. |] in
  (match Tinyml.Tensor.get_opt t ~r:1 ~c:2 with
   | Some v -> printf "get_opt ok = %g\n" v
   | None -> printf "get_opt out of range\n");
  (match Tinyml.Tensor.get_opt t ~r:5 ~c:0 with
   | Some v -> printf "get_opt ok = %g\n" v
   | None -> printf "get_opt out of range\n");
  let x = Tinyml.Tensor.of_array ~rows:1 ~cols:2 [| 1.; 2. |] in
  let w = Tinyml.Tensor.of_array ~rows:3 ~cols:2 [| 1.; 2.; 3.; 4.; 5.; 6. |] in
  let bias = Tinyml.Tensor.of_array ~rows:1 ~cols:2 [| 0.; 0. |] in
  (match Tinyml.Tensor.linear_relu_r ~x ~w ~bias with
   | Ok _ -> printf "linear_relu_r ok\n"
   | Error msg -> printf "linear_relu_r error: %s\n" msg)
