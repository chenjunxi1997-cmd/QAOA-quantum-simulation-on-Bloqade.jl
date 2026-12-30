using LinearAlgebra, Random, Statistics, Serialization, Printf, SHA
include("frozen.jl")
include("segment12.jl")
include_string(Main,join(src[10913:11257],"\n"))
include_string(Main,join(src[11261:11287],"\n"))
const noisy_lib=abspath(root,"nojump.so")
const excitations=Float64[count_ones(b) for b=0:4095]
function quickstep!(w,t,d,Om,phi,n)
    n==12 || error("12 sites only")
    dr=real.(d)
    shift=(minimum(dr)+maximum(dr))/2
    dr.-=shift
    # Gauge away the uniform laser phase, and restore it and the
    # common diagonal shift after propagation.
    if phi!=0
        @. w*=cis(phi*excitations)
    end
    di=imag.(d)
    R=maximum(abs,dr)+maximum(abs,di)+sum(abs,Om)/2
    count=ccall((:nojump12,noisy_lib),Cint,(Ptr{ComplexF64},Ptr{Float64},Ptr{Float64},Ptr{Float64},Cdouble,Cdouble,Ptr{ComplexF64}),
                w,dr,di,Om./2,R,t,zeros(ComplexF64,8192))
    count<0 && error("trajectory series failed")
    if phi!=0
        @. w*=cis(-phi*excitations-t*shift)
    else
        w.*=cis(-t*shift)
    end
    w
end
for r in (11046:11101,11182:11216)
    include_string(Main,replace(join(src[r],"\n"),"nz_expv!"=>"quickstep!",
        "nz_task"=>"quicktask","nz_traj"=>"quicktraj"))
end
function task12(i,p,mdl,s;label="warm",ntraj=300)
    cold=label=="cold"
    z=deserialize(joinpath(root,label,(cold ? "tl_annx_1" : "tl_hyb_0")*"_$(i)_1.jls"))
    g=graph12(i)
    l=z.layers[p]
    (;label=label,cond=z.cond,inst=i,rep=1,p=p,model=mdl,scale=s,
      x=l.xfull,ra_stored=-l.ybest,pos=nz_pos(g),edges=g.edges,
      weights=g.weights,cmax=g.cmax,pg=g.best_p_gnn,eps=cold ? 0. : .2,
      mixsign=cold ? 1. : -1.,Ωt=15.7,ntraj=ntraj,seed=1,
      cfg=nz_cfg(NZ_BASE_DEFAULT,mdl,s))
end
function comparison(label="warm")
    probes=label=="warm" ? ((20,10,1.),(2,3,.1),(12,5,2.),(13,1,.5)) :
                           ((6,20,1.),(2,20,2.),(4,5,1.),(16,10,.1))
    for (i,p,s) in probes
        tk=task12(i,p,"full",s;label,ntraj=4)
        a=nz_task(tk)
        b=quicktask(tk)
        err=maximum(abs,[a.ra-b.ra;a.raro-b.raro;a.popt-b.popt;a.best-b.best])
        @assert a.nj==b.nj && err<5e-7
        println((;i,p,s,err,original=a.t,fast=b.t));flush(stdout)
    end
end
function grid(label;ready=false)
    dir=joinpath(root,"noise_"*label)
    mkpath(dir)
    ps=label=="warm" ? [3,5,10,1,2] : [5,10,20,1,2,3,15]
    cases=[("full",s) for s in (1.,.1,.2,.3,.5,2.)]
    append!(cases,[("coh",1.),("inc",1.)])
    jobs=[(i,p,m,s) for (m,s) in cases for p in ps for i in [20;1:19]]
    if ready
        # Prime the two most costly depths while the other instances train.
        @assert label=="cold"
        filter!(job->job[2] in (15,20) && isfile(joinpath(root,label,"tl_annx_1_$(job[1])_1.jls")),jobs)
    end
    Threads.@threads :dynamic for (i,p,m,s) in jobs
        task=task12(i,p,m,s;label)
        f=joinpath(dir,"$(i)_$(p)_$(m)_$s.jls")
        digest=bytes2hex(sha256(reinterpret(UInt8,task.x)))
        if isfile(f)
            @assert deserialize(f).digest==digest
            continue
        end
        row=quicktask(task)
        @assert abs(row.ra0-row.ra_stored)<5e-7 && all(isfinite,row.raro)
        temp=f*".$(getpid()).tmp"
        serialize(temp,(;digest,row))
        if isfile(f)
            @assert deserialize(f).digest==digest
            rm(temp)
        else
            mv(temp,f)
        end
        println(label," ",i," ",p," ",m," ",s," ",mean(row.raro)," ",row.t);flush(stdout)
    end
end
for arg in ARGS
    if arg in ("check","check_cold")
        comparison(arg=="check" ? "warm" : "cold")
    elseif arg=="ready"
        grid("cold";ready=true)
    else
        arg in ("warm","cold") || error("unknown label: $arg")
        grid(arg)
    end
end
