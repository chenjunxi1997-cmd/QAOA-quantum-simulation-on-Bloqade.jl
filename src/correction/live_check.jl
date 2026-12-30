# Confirm the production Bloqade path, on both fresh and archived schedules.
include("test_segments.jl")
function live(label)
    cold=label=="cold"
    rows=String[]
    @testset "Bloqade vs refit $label" begin
        for i=1:20
            g=graph12(i)
            a=AtomList(g.atoms)
            for r=1:(cold ? 1 : 3)
                ckpt=(cold ? "tl_annx_1" : "tl_hyb_0")*"_$(i)_$r.jls"
                z=deserialize(joinpath(root,label,ckpt))
                for p in (cold ? (5,10,20) : (3,5,10))
                    l=z.layers[p]
                    x=l.xfull
                    score=cold ? loss_fn_weighted(x,a,g.edges,g.weights,12) :
                        loss_fn_warmstart_weighted(x,g.best_p_gnn,a,g.edges,g.weights,12)
                    ra=-score/g.cmax
                    residual=abs(ra+l.ybest)
                    @test residual<=5e-7
                    push!(rows,join((label,i,r,p,-l.ybest,ra,residual),","))
                end
            end
        end
    end
    open(joinpath(root,label,"production.csv"),"w") do io
        println(io,"label,i,r,p,stored,ra,residual")
        foreach(x->println(io,x),rows)
    end
end
foreach(live,ARGS)
