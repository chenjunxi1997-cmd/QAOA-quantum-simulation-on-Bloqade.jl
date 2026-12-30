using Test
include("core.jl")
checkfreeze()
reuse("verify.jl","b69ec2fc086042121707d693a5f6227a4d1526a24fd58ad46ffdb0920f2f22dc","const Kry=","function verify(")
@testset "Pulse, geometry and independent Y basis checks" begin
    @test length(keys4)==64
    @test length(unique(first.(keys4)))==40
    @test length(rows("forecast"))==1536
    open(out*"/krylov.csv","w") do io
        println(io,"seed,kind,n,p,arm,Q,error")
        for (i,key) in enumerate(keys4)
            g=sample(key)
            @test all(c->all(>=(0),c.h) && (c.arm=="A" ? all(iszero,c.m) : c.m[1]==1), candidates(g))
            i in (1,2,17,18,33,34,49,53,57,61) || continue
            n=g.n
            z=[1.0-2*((k>>(j-1))&1) for k=0:(1<<n)-1,j=1:n]
            d=vec(sum((z*g.J).*z,dims=2))/2
            C=.5 .-vec(sum((z*g.W).*z,dims=2))/(2sum(g.W))
            @test norm(C-g.C,Inf)<1e-12
            m=init(g.J,fill(.5,n))
            phi=ref(ComplexF64.(1:length(d) .== 1),d,fill(2.5π,n),.1,true)
            @test norm(m.v-phi)<1e-9
            for c in candidates(g)
                c.alpha==1 && c.p==(c.arm=="A" ? 3 : 5) || continue
                v=copy(phi)
                for (a,b) in eachcol(reshape(c.h,2,:))
                    v=ref(cis.(-a.*d).*v,d,fill(7.85,n),b,false)
                end
                err=norm(v-forward(m,c.h))
                @test err<1e-9
                println(io,join((g.key...,n,c.p,c.arm,Q(v,C),err),","))
            end
        end
    end
end
