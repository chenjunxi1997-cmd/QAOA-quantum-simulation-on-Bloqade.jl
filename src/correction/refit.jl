# Reuse the exact historical BO acquisition, seeds, and budgets, without
# loading the launcher, historical waveform evaluator or cached GP outputs.
using Optim, SpecialFunctions, Random, Statistics, Printf
include("frozen.jl")
include("segment12.jl")
const BOX_HI=(3π,2π/15.7)
ENV["QAOA_TL_RESCALE"]="mean"
for r in (459:481,581:587,642:653,804:810,8339:8408,8989:9057,9079:9739)
    include_string(Main,join(src[r],"\n"))
end
function tl_make_evf(g,c::String)
    f=evaluator(g,c,g.eps,g.sg)
    x->f(clamp.(x,0.,repeat(collect(BOX_HI),length(x)÷2)))
end
const cases=Dict("warm"=>(.2,-1.),"plus"=>(0.,1.),"plus02"=>(.2,1.),"zero"=>(0.,-1.),"e1"=>(.1,-1.),
                 "e3"=>(.3,-1.),"cold"=>(0.,1.),"ann"=>(0.,1.),"free"=>(0.,1.))
function batch(label,depth,reps; method=:tl_hyb,interp=false)
    eps,sg=cases[label]
    c=label in ("cold","ann","free") ? "cold_start" : "gnn_warmstart"
    folder=joinpath(root,label)
    mkpath(folder)
    graphs=[merge(graph12(i),(;eps,sg)) for i=1:20]
    function cached(run,file)
        dest=joinpath(folder,file*".jls")
        if isfile(dest)
            return deserialize(dest)
        end
        t=time()
        rec=run()
        serialize(dest*".tmp",rec)
        mv(dest*".tmp",dest)
        println(label," ",file," ",round(time()-t,digits=2)," s ",-rec.layers[end].ybest)
        flush(stdout)
        rec
    end
    pool=Vector{Any}(undef,20)
    Threads.@threads :dynamic for i in [10;setdiff(1:20,10)]
        pool[i]=cached("src_$i") do
            g=graphs[i]
            tl_source_task((;g,cond=c,p_max=depth,budget=80,seed=300000+1000i+tl_coff(c),
                           ghi1=label in ("cold","ann") ? 1. : BOX_HI[1],ghiall=label=="cold" ? 1. : BOX_HI[1]))
        end
        @assert length(pool[i].layers)>=depth
    end
    tasks=[(i,r) for r=1:reps for i=1:20]
    sort!(tasks,by=x->x in [(20,1),(2,3),(12,3),(13,3)] ? 0 : 1)
    Threads.@threads :dynamic for (i,r) in tasks
        cached("$(method)_$(Int(interp))_$(i)_$r") do
            ids=setdiff(1:20,i)
            sources=[(κ=pool[s].kmean,layers=pool[s].layers) for s in ids]
            tl_target_task((g=graphs[i],cond=c,method=method,rep=r,p_max=depth,budget=30,srcs=sources,
                sweep=30,nsweep=2,polish=150,ms_k=2,ms_b=30,ms_p=1,ann_gmax=1.,interp=interp,
                src_insts=ids,seed=400000+1000i+100r+tl_coff(c)))
        end
    end
end
if abspath(PROGRAM_FILE)==@__FILE__
    for name in ARGS
        name=="cold" ? batch(name,20,1;method=:tl_annx,interp=true) : batch(name,10,name=="warm" ? 3 : 1)
    end
end
