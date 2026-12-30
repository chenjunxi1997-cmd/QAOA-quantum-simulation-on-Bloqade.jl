include("hardware.jl")
using Test
reuse("verify.jl","b69ec2fc086042121707d693a5f6227a4d1526a24fd58ad46ffdb0920f2f22dc","const Kry=","function verify(")
# Independent direct time stepping in the laboratory basis (no CF4 or Chebyshev).
function rk4(c,d,n)
    v=zeros(ComplexF64,2^n);v[1]=1.
    function rhs(v,z)
        w=d.*v
        for j=1:n
            h=1<<(j-1)
            @inbounds for k=1:2h:length(v),i=k:k+h-1
                w[i]+=conj(z)/2*v[i+h]
                w[i+h]+=z/2*v[i]
            end
        end
        w.*(-im)
    end
    for (dt,a,b) in pulse(c)
        if a==b==0
            v .*= cis.(-dt.*d)
            continue
        end
        count=ceil(Int,dt/.00025)
        h=dt/count
        for i=1:count
            z=a+(i-1)*(b-a)/count
            dz=(b-a)/count
            k=rhs(v,z)
            l=rhs(v+h/2*k,z+dz/2)
            m=rhs(v+h/2*l,z+dz/2)
            o=rhs(v+h*m,z+dz)
            v+=h/6*(k+2l+2m+o)
        end
    end
    @test abs(norm(v)-1)<1e-8
    v
end
@testset "independent propagation" begin
    verifylock("FORECAST");verifylock("GRID")
    selected=getbest()
    tab=rows("hardware")
    grid=rows("grid")
    errors=Float64[];errhw=Float64[]
    for g in graphs()[1:4:end]
        n=g.n
        z=[1.0-2*((k>>(j-1))&1) for k=0:(1<<n)-1,j=1:n]
        d=vec(sum((z*g.J).*z,dims=2))/2
        cut=0.5 .-vec(sum((z*g.W).*z,dims=2))/(2sum(g.W))
        @test maximum(abs.(cut-g.C))<1e-11
        phi=ref(ComplexF64.(1:length(d) .== 1),d,fill(2.5π,n),.1,true)
        for arm in ("A","B","U")
            r=only(filter(r->r[1]==string(g.seed) && r[4:7]==["5","cap","GP",arm],selected))
            x=parse.(Float64,r[11:20])
            w=copy(phi)
            for (a,b) in eachcol(reshape(x,2,:))
                w=ref(cis.(-a*d).*w,d,fill(7.85,n),b,false)
            end
            push!(errors,abs(dot(cut,abs2.(w))-parse(Float64,r[10])))
            if n==10
                a,m=hw(g)
                t=only(filter(t->t[1:8]==r[1:8],tab))
                value=dot(cut,abs2.(rk4(discretize(x),m.d,n)))
                push!(errhw,abs(value-parse(Float64,t[12])))
            end
        end
        for (l,(a,b)) in enumerate(eachcol(reshape(template(g,5,"A"),2,:)))
            k=(4,9,20,29,39)[l]
            w=ref(cis.(-.05k/g.s*d).*phi,d,fill(7.85,n),b,false)
            t=only(filter(r->r[1]==string(g.seed) && r[4:5]==string.([l,k]),grid))
            push!(errors,abs(dot(cut,abs2.(w))-parse(Float64,t[6])))
            phi=ref(cis.(-a*d).*phi,d,fill(7.85,n),b,false)
        end
    end
    @show length(errors) maximum(errors) length(errhw) maximum(errhw)
    @test length(errors)==48 && maximum(errors)<1e-9
    @test length(errhw)==6 && maximum(errhw)<5e-7
end
