open Core

let layer ~w ~bias x =
  Tensor.relu (Tensor.linear ~x ~w ~bias)

let mlp ~w1 ~b1 ~w2 ~b2 x =
  let h = layer ~w:w1 ~bias:b1 x in
  layer ~w:w2 ~bias:b2 h

let mlp_fast ~w1 ~b1 ~w2 ~b2 x =
  let h = Tensor.linear_relu ~x ~w:w1 ~bias:b1 in
  Tensor.linear_relu ~x:h ~w:w2 ~bias:b2

let mlp_fast_u ~w1 ~b1 ~w2 ~b2 x =
  let h = Tensor.linear_relu_u ~x ~w:w1 ~bias:b1 in
  Tensor.linear_relu_u ~x:h ~w:w2 ~bias:b2
