using SparseArrays
include("core.jl")
locked()
# Even basis (|z> + |complement z>)/sqrt(2), first bit is least significant.
function operators(g)
    n=g.n;L=1<<n;D=L÷2
    z=[1.0-2*((k>>(j-1))&1) for k=0:L-1,j=1:n]
    x=[sparse([xor(k,1<<(j-1))+1 for k=0:L-1],1:L,ones(L),L,L) for j=1:n]
    Z=[spdiagm(z[:,j]) for j=1:n]
    Y=[im*x[j]*Z[j] for j=1:n]
    function block(H)
        @assert norm(H-reverse(reverse(H,dims=1),dims=2))<1e-10
        Matrix(H[1:D,1:D]+H[1:D,L:-1:D+1])
    end
    yy=block(sum(g.J[j,k]*(Y[j]*Y[k]) for k=2:n for j=1:k-1))
    yz=block(sum(g.J[j,k]*(Y[j]*Z[k]+Z[j]*Y[k]) for k=2:n for j=1:k-1))
    xx=block(sum(x))
    d=diagcost(g.J)[1:D]
    quartets=NTuple{4,Int}[]
    for i=1:n,j=i+1:n,k=j+1:n,l=k+1:n
        nodes=[i,j,k,l]
        adj=Int.(g.W[nodes,nodes].>0)
        minimum((I+adj)^3)>0 && push!(quartets,(i,j,k,l))
    end
    (;xx,yy,yz,d,z=z[1:D,:],D,quartets)
end
function lowest(G)
    @assert norm(G-G')<1e-9
    eig=eigen(Hermitian(G),1:3)
    @assert norm(G*eig.vectors-eig.vectors*Diagonal(eig.values))<1e-7
    @assert eig.values[3]-eig.values[1]>1e-9
    (;lo=first(eig.values),gap=eig.values[2]-eig.values[1],vecs=eig.vectors[:,eig.values.-eig.values[1].<1e-9])
end
function even(v,D)
    u=(v[1:D]+v[end:-1:D+1])/sqrt(2)
    u/norm(u),sum(abs2,u)
end
overlap(spec,u)=sum(abs2,spec.vecs'*u)
function correlations(g,A,u)
    pr=abs2.(u)
    corr=A.z'*(A.z.*pr)
    pair=sum(corr.*g.W)/sum(g.W)
    k4=0.
    for (i,j,k,l) in A.quartets
        q=sum(pr[t]*A.z[t,i]*A.z[t,j]*A.z[t,k]*A.z[t,l] for t=1:A.D)
        k4+=abs(q-corr[i,j]*corr[k,l]-corr[i,k]*corr[j,l]-corr[i,l]*corr[j,k])
    end
    pair,k4/length(A.quartets)
end
function dynamics(g)
    A=operators(g)
    io=IOBuffer()
    m=init(g.J,fill(.5,g.n))
    D=Diagonal(A.d)
    spec=[lowest(D+t*7.85A.xx) for t in (1.,-1.)]
    ix=findall(x->x<minimum(A.d)+1e-9,A.d)
    cg=sort(A.d)[2]-minimum(A.d)
    for p in (3,5),w in selected(g,p)
        w.arm in ("A","B","P") || continue
        v=copy(m.v)
        u,we=even(v,A.D)
        for l=1:p
            a,b=w.h[2l-1:2l]
            t=sgn(w.code,l)
            θ=15.7b*t
            angle=θ-π*ceil(Int,θ/π-.5)
            c=.5+sin(2θ)/(4θ)
            yz=sin(θ)^2/(2θ)
            G=(angle/2)*A.xx+b*((1-c)*A.yy+yz*A.yz)+(a+b*c)*D
            eff=lowest(G)
            prior=overlap(eff,u)
            cost=sum(abs2,u[ix])
            step!(v,m,w.h,w.code,l)
            u,now=even(v,A.D)
            @assert abs(we-now)<1e-9
            F=overlap(eff,u)
            mix=spec[t==1 ? 1 : 2]
            pair,k4=correlations(g,A,u)
            put(io,g.seed,g.f,p,w.arm,l,a,b,t,we,eff.gap,prior,F,1-F,
                real(dot(u,G*u))-eff.lo,cg,cost,mix.gap,overlap(mix,u),pair,k4,Q(v,g.C))
        end
        @assert abs(Q(v,g.C)-w.q)<1e-9
    end
    String(take!(io))
end
function runtracking()
    jobs=[Threads.@spawn dynamics(g) for g in graphs() if g.n==10]
    open(out*"/spectra.csv","w") do io
        println(io,"seed,f,p,arm,layer,gamma,beta,sign,even,gap,before,F,leak,excess,costgap,costF,mixgap,mixF,zz,k4,Q")
        foreach(t->print(io,fetch(t)),jobs)
    end
end
abspath(PROGRAM_FILE)==(@__FILE__) && (@time runtracking())
