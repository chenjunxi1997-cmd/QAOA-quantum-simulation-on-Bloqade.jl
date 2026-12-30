# The same cold chain appeared twice (two different warm configurations).
# Refit it once, retaining the original condition index for Random.seed!.
using Dates, Distributed, Optim, Statistics, SpecialFunctions, Random, Printf
include("frozen.jl")
include("segment12.jl")
const W_LOG_BUF=String[]
wlog(s,level)=(println(s);flush(stdout);push!(W_LOG_BUF,s))
const BOX_HI=(3π,2π/15.7)
ENV["QAOA_GP_VERSION"]="1"
for r in (459:481,581:810,6672:6672,6823:7150)
    body=replace(join(src[r],"\n"),"@everywhere "=>"")
    if first(r)==6823
        body=replace(body,"for cnd in CONDS\n"=>"for cnd in CONDS\n            cnd == g.condition || continue\n")
        # No fallback penalty on a failed propagation. Keep timing, beam,
        # GP, restart rules and the six-decimal lookup key of the paper.
        a=findfirst("                v = try",body)
        b=findfirst("                cache[key] = v; return v",body)
        body=body[1:first(a)-1]*"                v=g.objective(xs)*denom\n"*body[first(b):end]
    end
    include_string(Main,body)
end
function refit_baseline(i)
    g=graph12(i)
    condition="cold_start"
    config=merge(g,(;condition,denom=g.cmax,seed=parse(Int,split(split(filter(startswith("INSTANCE "),dataset)[i])[2],"=")[2]),
                     objective=evaluator(g,condition,0.,1.)))
    rec=run_one_layer_strategy_chain(config,1,5;strategy=:hybrid,layer_budget=300,beam_width=5)
    check=reference(g,condition,0.,1.)
    for p=1:5
        a=check(rec.outx[condition][p])
        @show p a rec.out[condition][p]
        @assert abs(a.ra-rec.out[condition][p])<=5e-7
    end
    serialize(joinpath(root,"baseline_cold_$i.jls"),rec)
end
refit_baseline(4)
