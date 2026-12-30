# Portable target schedules for checking the figures without deserializing Julia.
using Serialization, SHA
const folder="out_quantum_fix_v1"
function export_pulses()
    file=joinpath(folder,"pulses.csv")
    n=0
    open(file*".tmp","w") do io
        println(io,"label,i,r,p,method,seed,Omega,epsilon,sign,ra,T,sha256,"*
                   join(["gamma$(k)_us,beta$(k)_us" for k=1:20],","))
        for (tag,eps,sg) in [("warm",.2,-1),("cold",0.,1),("free",0.,1),("plus",0.,1),
                            ("plus02",.2,1),("zero",0.,-1),("e1",.1,-1),("e3",.3,-1)]
            for i=1:20,r=1:(tag=="warm" ? 3 : 1)
                name=(tag=="cold" ? "tl_annx_1" : "tl_hyb_0")*"_$(i)_$r.jls"
                z=deserialize(joinpath(folder,tag,name))
                seed=400000+1000i+100r+Int(z.cond=="gnn_warmstart")
                for l in z.layers
                    x=l.xfull
                    @assert length(x)==2*l.p && z.inst==i && z.rep==r
                    digest=bytes2hex(sha256(reinterpret(UInt8,x)))
                    println(io,join((tag,i,r,l.p,z.method,seed,15.7,eps,sg,-l.ybest,
                                     .1+sum(x),digest,x...),",")*repeat(",",40-length(x)))
                    n+=1
                end
            end
        end
    end
    @assert n==2200
    mv(file*".tmp",file;force=true)
    println("target schedules ",n)
end
export_pulses()
