using Test
include("core.jl")
reuse("verify.jl","b69ec2fc086042121707d693a5f6227a4d1526a24fd58ad46ffdb0920f2f22dc","const Kry=","function verify(")
@testset "Independent occupations, global phase and calibration" begin
    for prefix in ("","density/")
        table=rows(prefix*"matching")
        results=rows(prefix*"phases")
        seeds=unique(first.(table))
        @test length(seeds)==24 && length(results)==3360
        for seed in seeds
            pair=[sample((parse(Int,seed),k),table;density=prefix!="") for k in ("few","many")]
            a,b=pair
            @test prefix=="" ? sum(a.E)<sum(b.E) : sort(vec(a.W))≈sort(vec(b.W))
            a.n==12 && a.key[1]==parse(Int,first(seeds)) || continue
            for g in pair
                n=g.n
                occ=Float64.([(k>>(j-1))&1 for k=0:(1<<n)-1,j=1:n])
                C=vec(sum((occ*g.W).*(1 .-occ),dims=2))*2/sum(g.W)
                @test norm(g.C-C,Inf)<1e-12
                for e in (0.,-.005,.005)
                    d=2vec(sum((occ*(g.J./(1+e)^6)).*occ,dims=2))-2occ*vec(sum(g.J,dims=2))
                    phi=ref(ComplexF64.(1:length(d) .== 1),d,fill(2.5π,n),.1,true)
                    for c in candidates(g)
                        c.alpha==1 && c.arm=="B" && c.p==5 || continue
                        for r in results
                            r[1]==seed && r[2]==g.key[2] && parse(Float64,r[4])==e &&
                                r[5]=="5" && r[6]=="B" && r[9] in ("0","29") || continue
                            v=copy(phi)
                            for l=1:5
                                a,b=c.h[2l-1:2l]
                                x=isodd(parse(Int,r[9])>>(l-1)) ? -7.85 : 7.85
                                v=ref(cis.(-a.*d).*v,d,fill(x,n),b,false)
                            end
                            @test abs(Q(v,C)-parse(Float64,r[10]))<1e-9
                        end
                    end
                end
            end
        end
    end
end
