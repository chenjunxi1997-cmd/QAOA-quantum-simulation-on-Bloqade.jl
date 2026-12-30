using Random, Serialization, LinearAlgebra
include("frozen.jl")
include_string(Main,join(src[10913:11101],"\n"))
BLAS.set_num_threads(1)
const path="Local-Q3_QAOA_GSM_CSM"
const lines=readlines(joinpath(path,"instances_n12_inst20_16efd892.txt"))
function runextra()
    nb=nz_bits(12)
    println("kind,i,p,stored,raw,clock")
    for i=1:20
        idx=findall(startswith("INSTANCE"),lines)[i]
        readrow(k,T)=parse.(T,split(lines[idx+k])[2:end])
        pos=collect(eachcol(reshape(readrow(1,Float64),3,:))) .|> collect
        E=reshape(readrow(2,Int),2,:)
        w=readrow(3,Float64)
        cut=sum(w[j]*abs.(nb[:,a]-nb[:,c]) for (j,(a,c)) in enumerate(eachcol(E)))
        cut ./= maximum(cut)
        function check(kind,cond,p,stored,x,eps,sign)
            sch=nz_schedule(abs.(x),cond,pos,15.7;pg=readrow(4,Float64),eps=eps,mixsign=sign)
            function score()
                ψ,_=nz_traj(sch,nz_eint(nb,nz_vmat(pos)),nb,vec(sum(nb,dims=2)),12,0.,0.,MersenneTwister(1))
                dot(abs2.(ψ),cut)
            end
            cl=[0.;cumsum(sch.dur)]; t=0.; raw=score()
            om,de=copy(sch.Om),copy(sch.De)
            for (j,h) in enumerate(diff(cl))
                if h>0 && searchsortedlast(cl,t)!=j
                    k=searchsortedlast(cl,t)
                    sch.Om[j,:].=om[k,:];sch.De[j,:].=de[k,:]
                end
                t+=h
            end
            adj=om==sch.Om && de==sch.De ? raw : score()
            println(join((kind,i,p,stored,raw,adj),","));flush(stdout)
        end
        for (suffix,eps,sign) in [("",0.,1.),("_wsE_ws0.2",.2,-1.)]
            z=deserialize(joinpath(path,"ckpt_n12_p5_bs1_zygote_hybrid300_om15.7$suffix/task_i$(i)_s1.jls"))
            for c in keys(z.outx), (p,x) in z.outx[c]
                check("baseline"*suffix*c,c=="tqa_init" ? "cold_start" : c,p,z.out[c][p],x,eps,sign)
            end
        end
        for (suffix,c,f,lim) in [("ws0.2_wsE_","gnn_warmstart","src_i$(i)_gnn_warmstart.jls",10),("","cold_start","srcannx_i$(i)_cold_start_G1.0.jls",20)]
            z=deserialize(joinpath(path,"ckpt_tlsrc_n12_S80_$(suffix)om15.7",f))
            x=Float64[]
            for l in z.layers[1:lim]
                append!(x,l.ubest)
                check("src"*c,c,l.p,-l.ybest,x,0.2,-1.)
            end
        end
        # Fig. 9 ablation candidates. A checkpoint name alone does not establish
        # which variant was selected for the final figure.
        ablation=joinpath(path,"ckpt_tl_n12_S80_P5_T30_K19_mean_om15.7")
        for f in readdir(ablation)
            startswith(f,"t_i$(i)_") && endswith(f,".jls") || continue
            z=deserialize(joinpath(ablation,f))
            l=z.layers[5]
            check(replace(f,r"^t_i[0-9]+_|_r[0-9]+.jls$"=>""),z.cond,l.p,-l.ybest,l.xfull,0.,1.)
        end
        for (suffix,eps) in [("wsE_",0.),("ws0.1_wsE_",.1),("ws0.3_wsE_",.3),("",0.)]
            z=deserialize(joinpath(path,"ckpt_tl_n12_S80_P10_T30_K19_mean_$(suffix)om15.7/t_i$(i)_gnn_warmstart_tl_hyb_S30x2P150_M2x30p1_r1.jls"))
            for l in z.layers
                check("epsilon"*suffix,z.cond,l.p,-l.ybest,l.xfull,eps,isempty(suffix) ? 1. : -1.)
            end
        end
    end
end
runextra()
