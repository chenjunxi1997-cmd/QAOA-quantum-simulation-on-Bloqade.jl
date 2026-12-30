using Serialization, Statistics, SHA
const folder="out_quantum_fix_v1"
function export_grid(label)
    warm=label=="warm"
    @assert warm || label=="cold"
    rows=String[]
    ps=warm ? [1,2,3,5,10] : [1,2,3,5,10,15,20]
    for i=1:20
        ckpt=(warm ? "tl_hyb_0" : "tl_annx_1")*"_$(i)_1.jls"
        rec=deserialize(joinpath(folder,label,ckpt))
        for p in ps, m in ("full","coh","inc"), s in (m=="full" ? [.1,.2,.3,.5,1.,2.] : [1.])
            row=deserialize(joinpath(folder,"noise_"*label,"$(i)_$(p)_$(m)_$s.jls"))
            a=row.row
            x=rec.layers[p].xfull
            @assert row.digest==bytes2hex(sha256(reinterpret(UInt8,x)))
            @assert (a.inst,a.rep,a.p,a.model,a.scale,a.label,a.ntraj)==(i,1,p,m,s,label,300)
            @assert abs(a.ra0+rec.layers[p].ybest)<5e-7
            @assert abs(a.T-sum(x)-.1)<1e-10
            @assert length(a.ra)==length(a.raro)==300
            metrics=[a.ra0,a.ra0ro,mean(a.ra),std(a.ra)/sqrt(300),mean(a.raro),std(a.raro)/sqrt(300),a.popt,a.best...]
            @assert all(0 .<= metrics .<= 1+1e-8)
            push!(rows,join((label,i,p,m,s,a.ntraj,a.T,metrics...,row.digest),","))
        end
    end
    @assert length(rows)==length(ps)*160
    open(joinpath(folder,"noise_"*label*".csv"),"w") do io
        println(io,"label,i,p,model,scale,ntraj,T,ideal,ideal_ro,noisy,se,noisy_ro,se_ro,popt,best10,best100,best1000,sha256")
        foreach(x->println(io,x),rows)
    end
    println(label," PASS ",length(rows))
end
foreach(export_grid,ARGS)
