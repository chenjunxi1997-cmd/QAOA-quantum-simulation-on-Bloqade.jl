using LinearAlgebra, Statistics, Serialization, SHA
BLAS.set_num_threads(1)
const dest="out_quantum_stage2"
const lib=abspath(dest,"prop.so")
const dataset=deserialize(dest*"/graphs.jls")
const omega=15.7
const pulses=filter(z->z[1]=="cold" && z[4]=="5",
    [split(line,',') for line in readlines("out_quantum_fix_v1/pulses.csv")[2:end]])
@assert length(pulses)==20
const med=[median([parse(Float64,z[12+j]) for z in pulses]) for j=1:10]
schedule(s)=med ./ repeat([s,1.],5)
function diagcost(J)
    n=size(J,1)
    D=zeros(2^n)
    for i=1:n,j=i+1:n
        iszero(J[i,j]) && continue
        @inbounds @simd for k=0:length(D)-1
            D[k+1]+=J[i,j]*(1-2*(((k>>(i-1))⊻(k>>(j-1)))&1))
        end
    end
    D
end
cut(D)=(D[1] .- D)./(D[1]-minimum(D))
function evolve!(m,v,x,t)
    status=ccall((:pulse,lib),Cint,(Cint,Ptr{ComplexF64},Ptr{Float64},Cdouble,Cdouble,Cdouble,Ptr{ComplexF64}),
        m.n,v,m.d,x,m.bound+m.n*abs(x),t,m.buf)
    @assert status>=0
    v
end
function model(d)
    l=length(d)
    v=zeros(ComplexF64,l)
    v[1]=1
    m=(;n=trailing_zeros(l),d,bound=maximum(abs,d),v,buf=zeros(ComplexF64,2l))
    # S X S' = Y, S=diag(1,i), input is |0...0>.
    evolve!(m,v,π/0.4,0.1)
    for i in eachindex(v)
        v[i]*=im^(count_ones(i-1)%4)
    end
    m
end
function step!(m,y,v,a,b)
    @inbounds for k in eachindex(y)
        y[k]=cis(-a*m.d[k])*v[k]
    end
    evolve!(m,y,omega/2,b)
end
function path!(m,y,x)
    copyto!(y,m.v)
    for l=1:2:length(x)
        step!(m,y,y,x[l],x[l+1])
    end
    y
end
function score(v,c)
    @assert abs(sum(abs2,v)-1)<2e-10
    sum(abs2(v[i])*c[i] for i in eachindex(c))
end
function mx(v,n)
    sum(real(conj(v[k+1])*v[xor(k,1<<(j-1))+1]) for k=0:length(v)-1,j=1:n)/n
end
chi(J,g)=mean(prod(cos(2g*J[i,j]) for j=1:size(J,1)) for i=1:size(J,1))
function root(J,bound)
    lo=0.
    for i=1:ceil(Int,1000bound)
        hi=min(i/1000,bound)
        if chi(J,hi)<=0
            for _=1:36
                m=(lo+hi)/2
                chi(J,m)>0 ? (lo=m) : (hi=m)
            end
            return hi,true
        end
        lo=hi
    end
    bound,false
end
# Ideal X mixer, arbitrary Ising phase and arbitrary scoring weights.
function formula(W,J,cmax,g,t)
    n=size(W,1)
    s,c=sincos(t)
    ret=0.
    for i=1:n,j=i+1:n
        W[i,j]==0 && continue
        u=v=plus=minus=1.
        for k=1:n
            (k==i || k==j) && continue
            a=2g*J[i,k]
            b=2g*J[j,k]
            u*=cos(a)
            v*=cos(b)
            plus*=cos(a+b)
            minus*=cos(a-b)
        end
        zz=c*s*sin(2g*J[i,j])*(u+v)+s^2*(minus-plus)/2
        ret+=W[i,j]*(1-zz)/2
    end
    ret/cmax
end
line(io,args...)=println(io,join(args,","))
const grid=[(k,l) for k=0:26 for l=6:9]
function predict(g,io)
    d0=diagcost(g.W)
    C=(d0[1]-minimum(d0))/2
    z,ok=root(g.F,2.6/g.s)
    for (k,l) in grid
        a=k/10/g.s
        t=l*π/10
        b=t/omega
        raw=formula(g.W,g.F,C,a,t)
        adj=formula(g.W,g.F,C,a+.05+b/2,t)
        line(io,g.seed,k,l,a,b,raw,adj,chi(g.F,a),z,Int(ok))
    end
end
