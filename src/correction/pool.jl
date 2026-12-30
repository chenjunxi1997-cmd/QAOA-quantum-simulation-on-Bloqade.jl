using Random,Statistics,Printf,Optim,LinearAlgebra
const C6_VAL=2π*862690
AtomList(a)=a
include("frozen.jl")
for r in [2147:2171,3753:3760,4214:4279,4287:4312,2696:2713,2739:2791]
    include_string(Main,replace(join(src[r],"\n"),"@everywhere "=>"", "pmap("=>"map("))
end
for n=12:2:24
    pool=redirect_stdout(devnull) do
        build_graph_pool_weighted_target3d(12,20;n_list=[n])
    end
    println((n,length(pool)));flush(stdout)
end
