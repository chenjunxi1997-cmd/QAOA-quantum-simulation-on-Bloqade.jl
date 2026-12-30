using Optim
include("core.jl")
t=frozen("design","2617f0b94bbf0152cb76961dd1c7e80b3f8c2390add31a3b9aef0b3244bc2349")
include_string(Main,replace(t[first(findfirst("reuse(",t)):end],"3510000"=>"4610000"))
seal("INPUT",["graphs","attempts","bank"])
