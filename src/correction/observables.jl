# Reconstruct the sampling distribution, not just its expected cut.
using Statistics
include("segment12.jl")
function observations(label)
    cold=label=="cold"
    rows=[String[] for i=1:20]
    for i=1:20
        g=graph12(i)
        m=model(g,cold ? "cold_start" : "gnn_warmstart",.2,-1.)
        M=spdiagm(m.diag)+sum(m.drive[j]*X[j] for j=1:12)
        order=sortperm(g.cut)
        vals=g.cut[order]
        for r=1:(cold ? 1 : 3)
            z=deserialize(joinpath(root,label,(cold ? "tl_annx_1" : "tl_hyb_0")*"_$(i)_$r.jls"))
            for p in (cold ? [1,3,5,10,15,20] : [1,3,5,10])
                l=z.layers[p]
                v=m.v
                for (j,(γ,β)) in enumerate(eachcol(reshape(l.xfull,2,:)))
                    before=dot(g.cut,abs2.(v))
                    v=kry(M,β,cis.(-γ*g.D).*v)
                    Q=abs2.(v)
                    @assert abs(sum(Q)-1)<1e-9
                    ra=dot(Q,g.cut)
                    j==p && @assert abs(ra+l.ybest)<5e-7
                    # E[max] = largest cut minus the integral of the CDF^N.
                    F=cumsum(Q[order])[1:end-1]
                    best=[vals[end]-dot(diff(vals),F.^n) for n in (2,10,100,1000)]
                    push!(rows[i],join((label,i,r,p,j,γ,β,before,ra,sum(Q[g.cut.>1-1e-10]),best...),","))
                end
            end
        end
    end
    open(joinpath(root,label,"observables.csv"),"w") do io
        println(io,"label,i,r,p,k,gamma,beta,before,ra,popt,best2,best10,best100,best1000")
        for group in rows, line in group
            println(io,line)
        end
    end
    println(label," PASS ",sum(length,rows))
end
foreach(observations,ARGS)
