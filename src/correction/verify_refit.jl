using Statistics
include("segment12.jl")
# Rebuild the sparse operators and replay every archived winner from the
# initial state. No prefix sharing with the optimizer, no time corrections.
function verify(label)
    cold=label in ("cold","free")
    bounded=label=="cold"
    reps=label=="warm" ? 3 : 1
    depth=bounded ? 20 : 10
    c=cold ? "cold_start" : "gnn_warmstart"
    eps=Dict("warm"=>.2,"e1"=>.1,"e3"=>.3,"zero"=>0.,"plus02"=>.2,"plus"=>0.,"cold"=>0.,"free"=>0.)[label]
    sign=label in ("cold","plus","plus02","free") ? 1. : -1.
    folder=joinpath(root,label)
    results=Vector{Vector{String}}(undef,20)
    Threads.@threads for i=1:20
        g=graph12(i)
        re=reference(g,c,eps,sign)
        rows=String[]
        for r=0:reps
            filename=r==0 ? "src_$i" : (bounded ? "tl_annx_1" : "tl_hyb_0")*"_$(i)_$r"
            z=deserialize(joinpath(folder,filename*".jls"))
            @assert z.inst==i && z.cond==c && length(z.layers)==depth
            if r>0
                @assert z.rep==r && z.src_insts==setdiff(1:20,i)
            end
            x=Float64[]
            for (p,l) in enumerate(z.layers)
                x=r==0 ? vcat(x,l.ubest) : copy(l.xfull)
                @assert length(x)==2p && p==l.p && minimum(x)>=0
                @assert maximum(x[1:2:end])<=(bounded ? 1.0 : 3π)
                @assert maximum(x[2:2:end])<=2π/15.7
                a=re(x)
                residual=abs(a.ra+l.ybest)
                @assert residual<=5e-7 (label,i,r,p,residual)
                int=r>0 ? get(l.diag,:interp_win,0) : 0
                push!(rows,join((label,i,r,p,-l.ybest,a.ra,a.popt,a.T,l.nev,residual,int),","))
            end
        end
        results[i]=rows
    end
    dest=joinpath(folder,"verified.csv")
    open(dest*".tmp","w") do io
        println(io,"label,i,r,p,stored,ra,popt,T,nev,residual,interp")
        for rows in results, row in rows
            println(io,row)
        end
    end
    mv(dest*".tmp",dest;force=true)
    println(label," PASS ",sum(length,results));flush(stdout)
end
foreach(verify,ARGS)
