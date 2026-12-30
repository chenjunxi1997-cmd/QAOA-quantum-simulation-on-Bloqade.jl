# The historical program has a cluster launcher. Read only the pinned source
# from git so that the pre-fix failure remains reproducible after patching.
using SHA
const original=read(`git -C $(@__DIR__) show 0a5312bb14762ae1679219ea92875b30db9038ef:r3g_sge_integrated.jl`)
@assert bytes2hex(sha256(original))=="fcb1708a12ffdc3cff5054b691b9bf722a052afcd309ec85833c336c51fb2ae9"
const src=readlines(IOBuffer(original))
