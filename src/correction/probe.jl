ENV["JULIA_CONDAPKG_BACKEND"]="Null"
using Bloqade, Serialization, LinearAlgebra
BLAS.set_num_threads(1)
const OMEGA_T_REF=Ref(15.7)
const WS_EPS_G=0.2
const WS_MIXSIGN_G=-1.
const path="Local-Q3_QAOA_GSM_CSM"
const lines=readlines(joinpath(path,"instances_n12_inst20_16efd892.txt"))
include("frozen.jl")
include_string(Main,join(src[4583:4595],"\n"))
base=join(src[4685:4734],"\n")
include_string(Main,base)
include_string(Main,replace(base,"loss_fn_warmstart_weighted"=>"midpoint","emulate!(prob)"=>"""
for j in eachindex(prob.durations)
    hstep=prob.durations[j]
    hstep==0 && continue
    parentmodule(KrylovEvolution).emulate_step!(prob,j+1,clk[j]+hstep/2,hstep)
end
"""))
for i in [20,12,2,13]
    r=i==20 ? 1 : 3
    rec=deserialize(joinpath(path,"ckpt_tl_n12_S80_P10_T30_K19_mean_ws0.2_wsE_om15.7/t_i$(i)_gnn_warmstart_tl_hyb_S30x2P150_M2x30p1_r$r.jls"))
    idx=findall(startswith("INSTANCE"),lines)[i]
    readrow(k,T)=parse.(T,split(lines[idx+k])[2:end])
    atoms=AtomList(Tuple.(eachcol(reshape(readrow(1,Float64),3,:))))
    E=Tuple.(eachcol(reshape(readrow(2,Int),2,:)))
    w=readrow(3,Float64)
    cmax=parse(Float64,split(split(lines[idx+5])[2],"=")[2])
    for l in rec.layers
        l.p in [3,5,10] || continue
        args=(l.xfull,readrow(4,Float64),atoms,E,w,12)
        println((i,l.p,-l.ybest,-loss_fn_warmstart_weighted(args...)/cmax,-midpoint(args...)/cmax)); flush(stdout)
    end
end
