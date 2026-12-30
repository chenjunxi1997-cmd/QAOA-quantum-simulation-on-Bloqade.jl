include("noise.jl")
using Test
reuse("verify.jl","b69ec2fc086042121707d693a5f6227a4d1526a24fd58ad46ffdb0920f2f22dc","const Kry=","function verify(")
# Independent Arnoldi propagation with a complex diagonal, directly in the Y basis.
function arnoldi(v,d,x,t,prep)
    function action(u)
        w=d.*u
        for j=1:length(x)
            h=1<<(j-1)
            @inbounds for k=0:length(u)-1
                w[k+1]+=x[j]*u[1+xor(k,h)]*(prep ? ((k&h)==0 ? -im : im) : 1.)
            end
        end
        w
    end
    r,info=Kry.exponentiate(action,-im*t,v;ishermitian=false,krylovdim=48,tol=1e-11)
    @assert info.converged==1
    r
end
function replay(g,w,z,ctx)
    d=z.dpos+z.field+im*ctx.loss
    n=g.n
    v=ComplexF64.(1:length(d) .== 1)
    events=z.events
    clock=0.;idx=1
    function step(t,x,prep)
        stop=clock+t
        while clock<stop
            event=idx<=length(events) && events[idx][1]<stop
            next=event ? events[idx][1] : stop
            dt=next-clock
            v=normalize(isnothing(x) ? cis.(-dt.*d).*v : arnoldi(v,d,x,dt,prep))
            clock=next
            if event
                _,j,u=events[idx]
                b=1<<(j-1)
                excited=findall(k->(k-1)&b!=0,1:length(d))
                if u<2
                    v[excited].*=-1
                elseif u-2<norm(v[excited])^2
                    v[excited.-b]=normalize(v[excited])
                    v[excited].=0
                end
                idx+=1
            end
        end
    end
    step(.1,2.5π.*z.amp,true)
    for l=1:length(w.h)÷2
        a,b=w.h[2l-1:2l]
        off=(l==1 || sgn(w.code,l)!=sgn(w.code,l-1)) ? clamp(.08-a,0.,b) : 0.
        step(a+off,nothing,false)
        step(b-off,sgn(w.code,l)*7.85.*z.amp,false)
    end
    Q(v,g.C),Q(v,ctx.obs)
end
@testset "Independent noiseless and trajectory audit" begin
    gs=graphs()
    open(out*"/verification.csv","w") do io
        println(io,"seed,p,arm,trial,nominal_error,trajectory_error,readout_error")
        for (i,g) in enumerate(gs)
            ctx=context(g)
            for k in (0,1,7,111,2^g.n-1)
                y=[isodd(k>>(j-1)) ? .92 : .01 for j=1:g.n]
                rd=sum(g.W[j,l]*(y[j]+y[l]-2y[j]*y[l]) for j=1:g.n for l=1:g.n)/sum(g.W)
                @test abs(rd-ctx.obs[k+1])<1e-12
            end
            for p in (3,5)
                for w in protocols(g,p)
                    @test abs(sum(w.h)+.1-total(g,p))<1e-10
                    @test all(w.h[1:2:end].>=.04-1e-11)
                end
            end
            i in (1,5,9,13,17,21) || continue
            for p in (3,5)
                w=only(filter(w->w.arm==(p==3 ? "A" : "P"),selected(g,p)))
                v=ref(ComplexF64.(1:length(g.C) .== 1),ctx.d,fill(2.5π,g.n),.1,true)
                for l=1:p
                    a,b=w.h[2l-1:2l]
                    v=ref(cis.(-a.*ctx.d).*v,ctx.d,fill(7.85sgn(w.code,l),g.n),b,false)
                end
                @test abs(w.q-Q(v,g.C))<1e-9
                rng=MersenneTwister(g.seed+100000p+2000000)
                z=draw(g,p,rng)
                raw,rd,_=actual(ctx,g,w,z,:joint,.08)
                x,y=replay(g,w,z,ctx)
                @test maximum(abs.([raw-x,rd-y]))<1e-9
                put(io,g.seed,p,w.arm,1,abs(w.q-Q(v,g.C)),abs(raw-x),abs(rd-y))
            end
        end
    end
    # Deliberately force decay during preparation, Z in cost and decay in mixer.
    g=first(gs);ctx=context(g);w=first(selected(g,3))
    z=draw(g,3,MersenneTwister(310))
    events=[(.09,3,2.00001),(.12,1,1.),(.1+w.h[1]+.01,5,2.000001)]
    z=merge(z,(;events))
    @test abs(first(actual(ctx,g,w,z,:joint,.08))-first(replay(g,w,z,ctx)))<1e-9
end
