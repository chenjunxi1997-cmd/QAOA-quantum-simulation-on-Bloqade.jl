# Independently replay the rebuilt auxiliary sources, as done for the main runs.
include("fusion.jl")
function check_sources()
    folder=joinpath(root,"supplement")
    rows=String[]
    for file in sort(readdir(folder))
        endswith(file,".jls") && occursin("_src_",file) || continue
        z=deserialize(joinpath(folder,file))
        i=z.inst
        g=graph12(i)
        name=first(split(file,"_src_"))
        mode,e,sg=startswith(name,"C_") || startswith(name,"W_") ?
            (:warm,0.,1.) : only(filter(v->v[1]==name,variants))[3:5]
        if mode==:warm
            oracle=reference(g,z.cond,e,sg)
            score=x->oracle(x).ra
        else
            bias=bias_eval(g,mode;check=true)
            score=x->-bias(x)
        end
        x=Float64[]
        for l in z.layers
            x=vcat(x,l.ubest)
            ra=score(x)
            residual=abs(ra+l.ybest)
            @assert residual<=5e-7
            push!(rows,join((name,i,l.p,-l.ybest,ra,residual),","))
        end
    end
    open(joinpath(root,"aux_sources.csv"),"w") do io
        println(io,"set,i,p,stored,ra,residual")
        foreach(x->println(io,x),rows)
    end
    println("replayed source layers ",length(rows))
end
check_sources()
