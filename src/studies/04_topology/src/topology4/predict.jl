include("core.jl")
# One Strang step uses exact single-site rotations. For preparation use
# the S-conjugated X representation of Y, then restore S.
function split!(v,d,x,t,nsteps)
    h=t/nsteps
    half=cis.((-h/2).*d)
    for _=1:nsteps
        v .*= half
        for j in eachindex(x)
            u=cos(h*x[j])
            w=-im*sin(h*x[j])
            b=1<<(j-1)
            @inbounds for k=1:2b:length(d)
                @simd for i=k:k+b-1
                    a,z=v[i],v[i+b]
                    v[i]=u*a+w*z
                    v[i+b]=u*z+w*a
                end
            end
        end
        v .*= half
    end
    v
end
function surrogate(g,d,u,c,k)
    v=zeros(ComplexF64,length(d))
    v[1]=1.
    split!(v,d,fill(2.5π,g.n),.1,k)
    for i=0:length(d)-1
        v[i+1]*=im^(count_ones(i)%4)
    end
    for l=1:c.p
        a,b=c.h[2l-1:2l]
        t=c.m[l]*g.tau
        v .*= cis.((t-a).*d .- t.*(d.-u))
        split!(v,d,7.85 .*signs(g,c,l),b,k)
    end
    checked(v,g.C)
end
function forecast(g)
    io=IOBuffer()
    d,u,w=diagcost.((g.J,g.U,g.W))
    for c in candidates(g)
        r=[surrogate(g,d,u,c,k) for k=1:3]
        z=[surrogate(g,w,u,c,k) for k=1:2]
        println(io,join((g.key...,g.n,c.p,c.arm,c.alpha,.1+sum(c.h),join(c.m,"|"),
            r...,(4r[2]-r[1])/3,(4z[2]-z[1])/3),","))
    end
    String(take!(io))
end
@time batch(forecast,"forecast","seed,kind,n,p,arm,alpha,T,m,q1,q2,q3,R,blind")
open(out*"/LOCK.sha256","w") do io
    for f in ["attempts","graphs","bank","forecast"]
        println(io,hexfile(out*"/"*f*".csv"),"  ",f,".csv")
    end
end
