include("scan.jl")
verifylock("GRID")
# Propagate unnormalized parity components separately to test the interference term.
function parity()
    ref=Dict((parse(Int,t[1]),parse(Int,t[5]),parse(Int,t[6]),parse(Int,t[7]),t[8])=>parse(Float64,t[9])
             for t in rows("grid") if t[4]=="0.0" && t[2]=="12")
    errors=Float64[]
    open(out*"/parity.csv","w") do io
        println(io,"seed,p,mode,k,incoherent,interference,q0,qpi")
        for g in graphs()
            g.n==12 || continue
            m=init(g.J,fill(.5,g.n))
            for k=1:8
                z=copy(m.v)
                phase!(z,m,k/4,z)
                mix!(z,m,.15,:exact)
                for p in (3,5),mode in ("cap","fixed")
                    h=durations(g,p,mode,k)
                    function component(bit)
                        w=z.*(isodd.(g.occ).==bit)
                        for j=2:p
                            phase!(w,m,h.a[j],w)
                            mix!(w,m,h.b[j],:exact)
                        end
                        w
                    end
                    a,b=component(false),component(true)
                    @assert abs(dot(a,b))<1e-10
                    B=Q(a,g.C)+Q(b,g.C)
                    L=2real(dot(a,g.C.*b))
                    push!(errors,abs(B+L-ref[g.seed,0,k,p,mode]),abs(B-L-ref[g.seed,4,k,p,mode]))
                    put(io,g.seed,p,mode,k,B,L,B+L,B-L)
                end
            end
        end
    end
    @show length(errors) maximum(errors)
    @assert length(errors)==768 && maximum(errors)<1e-10
    seal("PARITY",["parity"])
end
@time parity()
