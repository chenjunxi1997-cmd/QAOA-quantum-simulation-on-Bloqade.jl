ENV["JULIA_CONDAPKG_BACKEND"]="Null"
using Bloqade, Test, Serialization, LinearAlgebra
const OMEGA_T_REF=Ref(15.7)
const WS_EPS_G=.2
const WS_MIXSIGN_G=-1.
BLAS.set_num_threads(1)
# Parse the production file, evaluate only the two physics blocks. Never
# start the cluster launcher or run an experiment as a side effect of testing.
program=read(joinpath(@__DIR__,"..","bloqade","r3g_sge_integrated.jl"),String)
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
if isfile("Local-Q3_QAOA_GSM_CSM/instances_n12_inst20_16efd892.txt")
    include("segment12.jl")
    @testset "archived chains vs independent segment propagation" begin
        for i in [20,12,2,13,4]
            g=graph12(i)
            a=AtomList(g.atoms)
            cold=i==4
            r=i==20 ? 1 : 3
            cond=cold ? "cold_start" : "gnn_warmstart"
            file=cold ? "ckpt_n12_p5_bs1_zygote_hybrid300_om15.7/task_i4_s1.jls" :
                "ckpt_tl_n12_S80_P10_T30_K19_mean_ws0.2_wsE_om15.7/t_i$(i)_gnn_warmstart_tl_hyb_S30x2P150_M2x30p1_r$r.jls"
            z=deserialize(joinpath("Local-Q3_QAOA_GSM_CSM",file))
            re=reference(g,cond,.2,-1.)
            for p in (cold ? (3,4,5) : (3,5,10))
                x=cold ? z.outx[cond][p] : z.layers[p].xfull
                stored=cold ? z.out[cond][p] : -z.layers[p].ybest
                ra=re(x).ra
                score=cold ? loss_fn_weighted(x,a,g.edges,g.weights,12) :
                    loss_fn_warmstart_weighted(x,g.best_p_gnn,a,g.edges,g.weights,12)
                reg=cold ? state_weighted(x,a,12) : state_warmstart_weighted(x,g.best_p_gnn,a,12)
                @test abs(ra+score/g.cmax)<=5e-7
                @test abs(ra-dot(abs2.(vec(reg.state)),g.cut))<=5e-7
                @test (abs(ra-stored)>5e-7)==(p>3)
                println((;i,p,stored,ra,residual=abs(ra+score/g.cmax)))
            end
        end
    end
end
