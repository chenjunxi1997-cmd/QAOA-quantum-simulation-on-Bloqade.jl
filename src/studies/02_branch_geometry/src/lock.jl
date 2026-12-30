include("follow.jl")
const out3=dest*"/lock"
const hold=deserialize(out3*"/graphs.jls")
@assert length(hold)==36
@assert length(unique([g.seed for g in vcat(dataset,newdata,hold)]))==114
function evalhold(g)
    C=cut(diagcost(g.W))
    d=diagcost(g.F)
    m=model(d)
    v=similar(m.v)
    vals=[score(step!(m,v,m.v,k/10/g.s,l*π/10/omega),C) for (k,l) in grid]
    x=schedule(g.s)
    d0=diagcost(g.W)
    estimate=[observe(d0+t*(d-d0),C,x) for t in (0.,.25,.5)]
    truevalue=score(path!(m,v,x),C)
    vals,(g.seed,g.n,g.f,g.s,estimate...,truevalue)
end
function finalstudy()
    forecasts(hold,out3)
    records=split.(readlines(out3*"/forecast.csv")[2:end],',')
    open(out3*"/frozen.csv","w") do io
        line(io,"seed,S,K,control,physical")
        for g in hold
            rows=filter(r->parse(Int,r[1])==g.seed,records)
            peak(j,left)=maximum(parse(Float64,r[j]) for r in rows if (parse(Int,r[2])<=10)==left)
            S,K=[peak(j,true)-peak(j,false) for j in (4,5)]
            line(io,g.seed,S,K,-.004529928299016021+1.1766098122510205*S-.09270428968809089*g.s,
                .017011663784368157+.9770017360662133*K-.03416364759586906*g.s)
        end
    end
    results=fetch.([Threads.@spawn evalhold(g) for g in hold])
    open(out3*"/observed.csv","w") do io
        line(io,"seed,k,l,score")
        for (vals,row) in results
            for (v,(k,l)) in zip(vals,grid)
                line(io,row[1],k,l,v)
            end
        end
    end
    open(out3*"/geometry.csv","w") do io
        line(io,"seed,n,family,scale,r0,r25,r50,full")
        for (_,row) in results
            line(io,row...)
        end
    end
end
finalstudy()
