# Dependency-aware rerun for Fig. 9(b) and Appendix E. Keep old chains only
# if every saved endpoint passes and the transfer input did not change.
include("fusion.jl")
const relative_ramp=Ref(false)
tl_depth_dep(c::String)=c=="gnn_bias" && relative_ramp[]
function tl_make_evf(g::NamedTuple,c::String)
    f=g.mode==:warm ? evaluator(g,c,g.eps,g.sg) : bias_eval(g,g.mode)
    x->f(clamp.(x,0.,repeat(collect(BOX_HI),length(x)÷2)))
end
const dest=joinpath(root,"supplement")
mkpath(dest)
function saved(run,file)
    path=joinpath(dest,file*".jls")
    isfile(path) && return deserialize(path)
    rec=run()
    serialize(path*".tmp",rec)
    mv(path*".tmp",path)
    rec
end
function source_ok(z,g,depth,allpoints)
    f=tl_make_evf(g,z.cond)
    x=Float64[]
    for l in z.layers[1:depth]
        if allpoints
            for j=1:size(l.U,2)
                abs(f(vcat(x,l.U[:,j]))-l.Y[j])<=5e-7 || return false
            end
        end
        x=vcat(x,l.ubest)
        abs(f(x)-l.ybest)<=5e-7 || return false
    end
    true
end
function runset(kind;fig9=false)
    name,sfx,mode,e,sg,bounded,ip=kind
    relative_ramp[]=mode==:interp
    depth=fig9 ? 5 : 10
    c=startswith(name,"C_") ? "cold_start" : mode==:warm ? "gnn_warmstart" : "gnn_bias"
    firstcap=name=="C_ann" || bounded
    port=fig9 && !firstcap
    graphs=[merge(graph12(i),(;mode,eps=e,sg)) for i=1:20]
    old=Vector{Any}(undef,20); pool=similar(old); theta=similar(old)
    srcdir=joinpath("Local-Q3_QAOA_GSM_CSM","ckpt_tlsrc_n12_S80"*sfx)
    srcbad=fill(false,20)
    Threads.@threads for i=1:20
        sf=bounded ? "srcannx_i$(i)_$(c)_G1.0.jls" : firstcap ? "srcann_i$(i)_$(c)_G1.0.jls" : "src_i$(i)_$(c).jls"
        z=deserialize(joinpath(srcdir,sf))
        old[i]=z
        g=graphs[i]
        @assert z.inst==i && z.cond==c
        srcbad[i]=!source_ok(z,g,depth,port)
        pool[i]=if srcbad[i]
            saved("$(name)_src_$i") do
                tl_source_task((;g,cond=c,p_max=depth,budget=80,seed=300000+1000i+tl_coff(c),
                    ghi1=firstcap ? 1. : BOX_HI[1],ghiall=bounded ? 1. : BOX_HI[1]))
            end
        else
            z
        end
        if port
            theta[i]=srcbad[i] ? tl_srcgp_task((layers=pool[i].layers,seed=500000+1000i+tl_coff(c))) :
                deserialize(joinpath(srcdir,"srcgp_i$(i)_$(c).jls"))
        end
    end
    println(name," affected sources ",findall(srcbad));flush(stdout)
    phys=map(graphs) do g
        line=filter(startswith("META "),dataset)[g.inst]
        m=Dict(split(z,"=")[1]=>parse(Float64,split(z,"=")[2]) for z in split(line)[2:end])
        [std(g.weights;corrected=false)/mean(g.weights),m["unwanted"],m["fidelity"]]
    end
    F=reduce(hcat,phys)
    F=(F.-mean(F,dims=2))./std(F,dims=2,corrected=false)
    jobs=Tuple[]
    if fig9
        dir=joinpath("Local-Q3_QAOA_GSM_CSM","ckpt_tl_n12_S80_P5_T30_K19_mean_om15.7")
        for file in sort(readdir(dir))
            occursin("_$(c)_",file) && endswith(file,".jls") || continue
            t=deserialize(joinpath(dir,file))
            (firstcap==(t.method in (:tl_ann,:tl_annx)) && bounded==(t.method==:tl_annx)) || continue
            push!(jobs,(t,occursin("_I_",file)))
        end
        @assert length(jobs)==(name=="C_ann" ? 120 : bounded ? 60 : 240)
    else
        for i=1:20
            push!(jobs,(first(archived(kind,i)),ip))
        end
    end
    rows=Vector{String}(undef,length(jobs))
    Threads.@threads for j in eachindex(jobs)
        t,interp=jobs[j]; i=t.inst; r=t.rep; method=t.method; g=graphs[i]
        ids=setdiff(1:20,i)
        @assert t.src_insts==ids && t.cond==c
        seed=400000+1000i+100r+tl_coff(c)
        f=tl_make_evf(g,c)
        bad=any(l->abs(f(l.xfull)-l.ybest)>5e-7,t.layers)
        srcs=[(κ=pool[s].kmean,layers=pool[s].layers) for s in ids]
        changed=false
        if method in TL_PORT_METHODS
            weights=method==:tl_port ? ones(19) : [exp(-sum(abs2,F[:,i]-F[:,s])/(2*.5^2*3)) for s in ids]
            weighted=[merge(srcs[h],(θ=theta[s],w=max(weights[h],.05maximum(weights)))) for (h,s) in enumerate(ids)]
            changed=any(srcbad[ids])
        elseif method!=:m52_hyb && any(srcbad[ids])
            before=[(κ=old[s].kmean,layers=old[s].layers) for s in ids]
            points(s,p)=tl_source_pool(s,p,tl_kappa(g,"mean"),seed+31p).pts
            changed=any(p->points(before,p)!=points(srcs,p),1:depth)
        end
        rec=if bad || changed
            saved("$(name)_$(method)_$(Int(interp))_$(i)_$r") do
                tl_target_task((;g,cond=c,method,rep=r,p_max=depth,budget=30,srcs=method in TL_PORT_METHODS ? weighted : srcs,
                    sweep=30,nsweep=2,polish=150,ms_k=2,ms_b=30,ms_p=1,ann_gmax=1.,interp,src_insts=ids,seed))
            end
        else
            t
        end
        re=if bad || changed
            if mode==:warm
                oracle=reference(g,c,e,sg)
                x->oracle(x).ra
            else
                oracle_bias=bias_eval(g,mode;check=true)
                x->-oracle_bias(x)
            end
        else
            x->-f(x)
        end
        out=String[]
        for (p,l) in enumerate(rec.layers)
            val=re(l.xfull)
            @assert abs(val+l.ybest)<=5e-7
            push!(out,join((name,i,r,method,Int(interp),p,-t.layers[p].ybest,val,Int(bad),Int(changed),l.nev),","))
        end
        rows[j]=join(out,"\n")
    end
    open(joinpath(dest,name*".csv"),"w") do io
        println(io,"set,i,r,method,interp,p,stored,ra,failed,input_changed,nev")
        foreach(x->println(io,x),rows)
    end
    println(name," PASS ",length(jobs));flush(stdout)
end
const figcases=[("C_free","_om15.7",:warm,0.,1.,false,false),("W_free","_om15.7",:warm,0.,1.,false,false),
                ("C_ann","_om15.7",:warm,0.,1.,false,true),("C_annx","_om15.7",:warm,0.,1.,true,true)]
for k in ARGS
    k=="fig9" ? foreach(x->runset(x;fig9=true),figcases) : runset(variants[parse(Int,k)])
end
