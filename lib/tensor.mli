open Core

type t = {
  rows : int;
  cols : int;
  data : float array;
}

val of_array : rows:int -> cols:int -> float array -> t
val get : t -> r:int -> c:int -> float
val get_opt : t -> r:int -> c:int -> float option
val matmul : t -> t -> t
val relu : t -> t
val add_bias : t -> t -> t
val linear : x:t -> w:t -> bias:t -> t
val linear_relu : x:t -> w:t -> bias:t -> t
val linear_relu_u : x:t -> w:t -> bias:t -> t
val linear_relu_r : x:t -> w:t -> bias:t -> (t, string) result
