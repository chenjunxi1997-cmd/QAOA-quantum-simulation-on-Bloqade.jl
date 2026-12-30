ENV["JULIA_CONDAPKG_BACKEND"]="Null"
using Bloqade, Test, Serialization, LinearAlgebra
const OMEGA_T_REF=Ref(15.7)
const WS_EPS_G=.2
const WS_MIXSIGN_G=-1.
BLAS.set_num_threads(1)
# Parse the production file, evaluate only the two physics blocks. Never
# start the cluster launcher or run an experiment as a side effect of testing.
program=read(joinpath(@__DIR__,"..","src","bloqade","r3g_sge_integrated.jl"),String)
Meta.parseall(program)
function definitions(start,stop)
    a=first(findfirst(start,program))
    b=first(findnext(stop,program,a))
    include_string(Main,program[a:prevind(program,b)])
end
definitions("function maxcut_ev(reg::","# ── GSM+CSM")
definitions("function maxcut_ev_weighted(reg::","end # @everywhere begin (maxcut_ev_weighted")
@testset "segment order, zeros and tiny durations" begin
    a=AtomList([(0.,0.,0.),(11.,0.,0.)])
    e=[(1,2)]; w=[1.]; pg=[.23,.84]
    u=[.42,.17,.81,.21]
    for v in (u,[0.,0.,u...,0.,0.],[.42,.17,0.,0.,.81,.21],
              [.42,.17,1e-18,0.,.81,.21])
        @test loss_fn(v,a,e,2)≈loss_fn_weighted(u,a,e,w,2) atol=1e-9
        @test loss_fn_warmstart(v,pg,a,e,2)≈loss_fn_warmstart_weighted(u,pg,a,e,w,2) atol=1e-9
        @test loss_fn_bias_weighted(v,pg,a,e,w,2;mode=:geo,r=1.)≈loss_fn_bias_weighted(u,pg,a,e,w,2;mode=:geo,r=1.) atol=1e-9
        @test state_weighted(v,a,2).state≈state_weighted(u,a,2).state atol=1e-9
        @test state_warmstart_weighted(v,pg,a,2).state≈state_warmstart_weighted(u,pg,a,2).state atol=1e-9
    end
end

# Compare corrected, portable pulses with an independent sparse propagator.
include(joinpath(@__DIR__,"..","src","correction","segment12.jl"))
@testset "12-site winners vs sparse propagation" begin
    rows=readlines(joinpath(@__DIR__,"..","data","01_corrected","pulses.csv"))
    for (label,i,r,p) in [("warm",20,1,10),("warm",2,3,5),("warm",12,3,10),("warm",13,3,4),("cold",4,1,5)]
        line=only(filter(l->startswith(l,"$label,$i,$r,$p,"),rows))
        fields=split(line,',')
        x=parse.(Float64,fields[13:12+2p])
        g=graph12(i)
        a=AtomList(g.atoms)
        cold=label=="cold"
        ref=reference(g,cold ? "cold_start" : "gnn_warmstart",.2,-1.)
        ra=ref(x).ra
        score=cold ? loss_fn_weighted(x,a,g.edges,g.weights,12) :
                    loss_fn_warmstart_weighted(x,g.best_p_gnn,a,g.edges,g.weights,12)
        @test abs(ra+score/g.cmax)<=5e-7
        @test abs(ra-parse(Float64,fields[10]))<=5e-7
    end
end
