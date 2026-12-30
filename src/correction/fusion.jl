# Appendix E: identify the published rows from the archived parameter chains.
include("refit.jl")
const variants=[
    ("E0_hyb","_wsE_om15.7",:warm,0.,-1.,false,false),
    ("E0_annx","_wsE_om15.7",:warm,0.,-1.,true,true),
    ("O0_annx","_om15.7",:warm,0.,1.,true,true),
    ("O15_annx","_ws0.15_om15.7",:warm,.15,1.,true,true),
    ("O30_annx","_ws0.3_om15.7",:warm,.3,1.,true,true),
    ("B1_annx","_om15.7_bl0.5r0.7",:geo,0.,-1.,true,true),
    ("B2_hyb","_om15.7_bint",:interp,0.,-1.,false,true),
    ("B2_annx","_om15.7_bint",:interp,0.,-1.,true,true),
    ("B3_hyb","_om15.7_beg0.7",:egeo,0.,-1.,false,false)]
function bias_model(g,mode)
    pc=clamp.(g.best_p_gnn,1e-6,1-1e-6)
    q=2pc.-1
    amp=2sqrt.(pc.*(1 .-pc))
    pe=mode==:geo ? (1 .+.5q./sqrt.(1 .+(.5q).^2))/2 : pc
    init=model(merge(g,(best_p_gnn=pe,)),"gnn_warmstart",0.,-1.).v
    drift=7.85*(Z*q)
    function mixer(k,p)
        b=mode==:interp ? (p==1 ? 1. : 1-(k-1)/(p-1)) : .7^(k-1)
        diag=g.D-(mode==:geo ? .5b : b)*drift
        drive=mode==:geo ? fill(7.85,12) : 7.85*(b*amp .+ (1-b))
        (;diag,drive,R=maximum(abs,diag)+sum(abs,drive))
    end
    init,mixer
end
function bias_eval(g,mode;check=false)
    init,mixer=bias_model(g,mode)
    work=zeros(ComplexF64,8192)
    ms=[[mixer(k,p) for k=1:p] for p=1:10]
    cache=[copy(init) for j=1:11]
    prev=Float64[]
    function score(x)
        p=length(x)÷2
        k=0
        if mode!=:interp || length(x)==length(prev)
            while k<p && 2k<length(prev) && x[2k+1]==prev[2k+1] && x[2k+2]==prev[2k+2]
                k+=1
            end
        end
        for j=k+1:p
            m=ms[p][j]; w=cache[j+1]
            @. w=cis(-x[2j-1]*g.D)*cache[j]
            if check
                h=spdiagm(m.diag)+sum(m.drive[i]*X[i] for i=1:12)
                w.=kry(h,x[2j],w)
            else
                n=ccall((:mix12,libmix),Cint,(Ptr{ComplexF64},Ptr{Float64},Ptr{Float64},Cdouble,Cdouble,Ptr{ComplexF64}),
                        w,m.diag,m.drive,m.R,x[2j],work)
                @assert n>=0
            end
        end
        copyto!(resize!(prev,length(x)),x)
        @assert abs(sum(abs2,cache[p+1])-1)<1e-9
        -dot(abs2.(cache[p+1]),g.cut)
    end
end
function archived(kind,i)
    name,sfx,mode,e,sg,bounded,ip=kind
    cond=mode==:warm ? "gnn_warmstart" : "gnn_bias"
    method=bounded ? "tl_annx" : "tl_hyb"
    tag=(bounded ? "_GA1.0" : "")*(ip ? "_I" : "")
    tf="t_i$(i)_$(cond)_$(method)_S30x2P150_M2x30p1$(tag)_r1.jls"
    sf=bounded ? "srcannx_i$(i)_$(cond)_G1.0.jls" : "src_i$(i)_$(cond).jls"
    t=deserialize(joinpath("Local-Q3_QAOA_GSM_CSM","ckpt_tl_n12_S80_P10_T30_K19_mean"*sfx,tf))
    s=deserialize(joinpath("Local-Q3_QAOA_GSM_CSM","ckpt_tlsrc_n12_S80"*sfx,sf))
    @assert t.src_insts==setdiff(1:20,i)
    t,s
end
function scan()
    println("variant,i,p,stored,raw,src_stored,src_raw")
    for kind in variants, i=1:20
        name,sfx,mode,e,sg,bounded,ip=kind
        t,s=archived(kind,i)
        g=graph12(i)
        f=mode==:warm ? evaluator(g,t.cond,e,sg) : bias_eval(g,mode)
        x=Float64[]
        for p=1:10
            a,b=t.layers[p],s.layers[p]
            append!(x,b.ubest)
            println(join((name,i,p,-a.ybest,-f(a.xfull),-b.ybest,-f(x)),","))
        end
        flush(stdout)
    end
end
abspath(PROGRAM_FILE)==(@__FILE__) && scan()
