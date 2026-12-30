# Appendix D. Follow the actual pulse, recomputing the two parity blocks
# of the layer generator; do not identify exp(-i H_eff) with the product.
using Random, Statistics
include("segment12.jl")
const drive=sum(X)
function ends(H,u,which)
    ev,vecs,info=K.eigsolve(H,u,1,which;ishermitian=true,krylovdim=56,tol=2e-9,maxiter=300)
    @assert info.converged>=1
    @assert norm(H*vecs[1]-ev[1]*vecs[1])<1e-7
    ev[1],vecs[1]
end
function track(i,label)
    g=graph12(i)
    zz=spdiagm(g.D)
    function pair(j,k)
        a=collect(g.atoms[j]); b=collect(g.atoms[k])
        2π*862690/4/norm(a.-b)^6
    end
    yy=sum(pair(j,k)*(Y[j]*Y[k]) for j=1:12 for k=j+1:12)
    yz=sum(pair(j,k)*(Y[j]*spdiagm(Z[:,k])+spdiagm(Z[:,j])*Y[k]) for j=1:12 for k=j+1:12)
    M=zz+7.85drive
    u=randn(MersenneTwister(1000+i),ComplexF64,2048)
    base=label=="base"
    path=base ? (i==4 ? joinpath(root,"baseline_cold_4.jls") :
        joinpath("Local-Q3_QAOA_GSM_CSM","ckpt_n12_p5_bs1_zygote_hybrid300_om15.7/task_i$(i)_s1.jls")) :
        joinpath(root,label,"tl_annx_1_$(i)_1.jls")
    rec=deserialize(path)
    rows=String[]
    for p in (base ? [5] : [5,10,20])
        v=model(g,"cold_start",0.,1.).v
        x=base ? rec.outx["cold_start"][p] : rec.layers[p].xfull
        for (k,(γ,β)) in enumerate(eachcol(reshape(x,2,:)))
            θ=15.7β; ell=ceil(Int,θ/π-.5); t=θ-π*ell
            a=θ==0 ? 1. : .5+sin(2θ)/(4θ)
            m=θ==0 ? 0. : sin(θ)^2/(2θ)
            B=a*zz+(1-a)*yy+m*yz
            w=cis.(-γ*g.D).*v
            v=kry(M,β,w)
            flip(z)=isodd(ell) ? reverse(z) : z
            product=flip(kry(drive,t/2,kry(B,β,w)))
            function spectrum(angle)
                G=(angle/2)*drive+β*B+γ*zz
                A=G[1:2048,1:2048]; D=G[1:2048,4096:-1:2049]
                even=A+D; odd=A-D
                # Both sectors are needed for the full spectral width.
                lo,state=ends(even,u,:SR)
                low=min(lo,first(ends(odd,u,:SR)))
                high=max(first(ends(even,u,:LR)),first(ends(odd,u,:LR)))
                sym=v[1:2048]+v[4096:-1:2049]
                (real(dot(v,G*v))-low)/(high-low),abs2(dot(state,sym))/sum(abs2,sym)
            end
            active=15.7*(γ+β)+abs(t)>=.05
            energy,F=active ? spectrum(t) : (NaN,NaN)
            physical=active && k==1 ? first(spectrum(θ)) : NaN
            push!(rows,join((label,i,p,k,γ,β,ell,Int(active),abs2(dot(product,v)),energy,F,physical),","))
        end
        ra=dot(g.cut,abs2.(v))
        @assert abs(ra-(base ? rec.out["cold_start"][p] : -rec.layers[p].ybest))<=5e-7
    end
    rows
end
function tracking(label)
    dir=joinpath(root,"tracking")
    mkpath(dir)
    Threads.@threads for i in 1:20
        file=joinpath(dir,"$(label)_$i.csv")
        isfile(file) && continue
        rows=track(i,label)
        open(file*".tmp","w") do io
            println(io,"label,i,p,k,gamma,beta,ell,active,fidelity,energy,F,physical1")
            foreach(s->println(io,s),rows)
        end
        mv(file*".tmp",file)
        println(label," PASS ",i);flush(stdout)
    end
end
foreach(tracking,ARGS)
