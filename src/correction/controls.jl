include("segment12.jl")
function controls()
    omega=String[]; base=String[]
    for i=1:20
        g=graph12(i)
        for c in ("cold_start","gnn_warmstart")
            m=model(g,c,0.,1.)
            for W in (1.,2.,4.,8.,15.7)
                file="om_i$(i)_$(c)_W$W.jls"
                z=deserialize(joinpath("Local-Q3_QAOA_GSM_CSM","ckpt_omscan_n12_G60",file))
                @assert (z.Ωt,z.inst,z.cond)==(W,i,c)
                H=spdiagm(g.D+(W/15.7)*(m.diag-g.D))+(W/15.7)*sum(m.drive[j]*X[j] for j=1:12)
                v=kry(H,z.x[2],cis.(-z.x[1]*g.D).*m.v)
                ra=dot(abs2.(v),g.cut)
                push!(omega,join((i,c,W,z.x...,z.ra,ra,abs(ra-z.ra)),","))
            end
        end
        for (c,label,suffix) in [("cold_start","cold",""),("tqa_init","tqa",""),
            ("gnn_warmstart","plus",""),("gnn_warmstart","warm","_wsE_ws0.2")]
            old=deserialize(joinpath("Local-Q3_QAOA_GSM_CSM","ckpt_n12_p5_bs1_zygote_hybrid300_om15.7$suffix/task_i$(i)_s1.jls"))
            fresh=label=="cold" && i==4
            z=fresh ? deserialize(joinpath(root,"baseline_cold_4.jls")) : old
            re=reference(g,c,label=="warm" ? .2 : 0.,label=="warm" ? -1. : 1.)
            function calls(a,p)
                line=only(filter(x->occursin("p=$p $c",x),a.logbuf))
                parse(Int,match(r"\[(\d+)次演化",line).captures[1])
            end
            for p=1:5
                a=re(z.outx[c][p])
                @assert abs(z.out[c][p]-a.ra)<5e-7
                push!(base,join((i,label,p,old.out[c][p],a.ra,a.T,calls(old,p),calls(z,p),Int(fresh)),","))
            end
        end
    end
    for (name,header,rows) in (("omega","i,cond,W,gamma,beta,stored,ra,residual",omega),
                               ("baseline","i,label,p,stored,ra,T,oldnev,nev,refit",base))
        open(joinpath(root,"$name.csv"),"w") do io
            println(io,header)
            foreach(s->println(io,s),rows)
        end
    end
    err=maximum(parse(Float64,last(split(x,","))) for x in omega)
    @show err
    @assert err<5e-7
end
controls()
