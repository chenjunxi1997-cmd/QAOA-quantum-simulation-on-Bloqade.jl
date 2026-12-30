# Legacy run recipes

These Julia snippets record the old parameter choices. They are separate examples for expert use, not a workflow to run sequentially. Start Julia in the repository root. Several examples refer to historical checkpoints and are included only to document settings. For current results follow the root README.

## Cell 1

~~~julia
ENV["JULIA_NWORKERS"] = "3"
ENV["JULIA_NO_CKPT"] = "1"
run(`julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl gnn_batch_qaoa_weighted 12 3 3 8000 20 zygote 1 1.0 0 layerwise_grid 60`)
~~~

## Cell 2

~~~julia
ENV["JULIA_NWORKERS"] = "10"
run(`julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl gnn_batch_qaoa_weighted 12 5 20 8000 20 zygote 1 1.0 0 hybrid 300 5`)
~~~

## Cell 3

~~~julia
ENV["JULIA_NWORKERS"] = "12"
run(`julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl gnn_batch_qaoa_weighted 12 5 20 8000 20 zygote 1 1.0 0 hybrid 300 5 both`)
~~~

## Cell 4

~~~julia
ENV["JULIA_NWORKERS"] = "12"
run(`julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl kernel_ablation 12 20 3 500 2 gsmcsm_v2,gsmcsm_v2hp,matern52,random`)
~~~

## Cell 5

~~~julia
ENV["JULIA_NWORKERS"] = "12"
run(`julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl kernel_ablation 12 20 1 300 3 gsmcsm_v2,gsmcsm_v2ms,gsmcsm_v1,matern52,rbf,random`)
~~~

## Cell 6

~~~julia
base = pwd()
out  = joinpath(base, "Local-Q3_QAOA_GSM_CSM")
inst = joinpath(out, "instances_n12_inst20_16efd892.txt")
env  = ("JULIA_NWORKERS"=>"12", "QAOA_OUTDIR"=>out, "QAOA_INSTANCES"=>inst,
        "QAOA_ABL_BASELINE"=>"ckpt_n12_p5_bs1_zygote_hybrid300", "QAOA_TL_RESCALE"=>"mean")

withenv(env...) do
    cd(base) do
        run(`julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl transfer_bo 12 20 5 30 1`)
    end
end
~~~

## Cell 7

~~~julia
base = pwd()
out  = joinpath(base, "Local-Q3_QAOA_GSM_CSM")
inst = joinpath(out, "instances_n12_inst20_16efd892.txt")
env  = ("JULIA_NWORKERS"=>"12", "QAOA_OUTDIR"=>out, "QAOA_INSTANCES"=>inst,
        "QAOA_ABL_BASELINE"=>"ckpt_n12_p5_bs1_zygote_hybrid300", "QAOA_TL_RESCALE"=>"mean")
meths = "matern52,tl_nm,tl_init,tl_mean,tl_mtgp,tl_hyb,m52_hyb,tl_full"

withenv(env..., "QAOA_TL_FULL_BUDGET"=>"600") do
    cd(base) do
        run(`julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl transfer_bo 12 20 5 30 1 $meths`)
    end
end
~~~

## Cell 8

~~~julia
withenv(env...) do
    cd(base) do
        run(`julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl transfer_bo 12 20 5 30 2 $meths`)
    end
end
~~~

## Cell 9

~~~julia
base = pwd()
out  = joinpath(base, "Local-Q3_QAOA_GSM_CSM")
inst = joinpath(out, "instances_n12_inst20_16efd892.txt")
env  = ("JULIA_NWORKERS"=>"12", "QAOA_OUTDIR"=>out, "QAOA_INSTANCES"=>inst,
        "QAOA_ABL_BASELINE"=>"ckpt_n12_p5_bs1_zygote_hybrid300", "QAOA_TL_RESCALE"=>"mean",
        "QAOA_TL_SWEEP"=>"30", "QAOA_TL_NSWEEP"=>"2", "QAOA_TL_POLISH"=>"150")

for eps in ("0.05", "0.1", "0.2", "0.3")
    withenv(env..., "QAOA_WS_EPS"=>eps, "QAOA_TL_CONDS"=>"gnn_warmstart",
            "JULIA_LOG_FILE"=>joinpath(base, "eps_$(eps).log")) do
        cd(base) do
            run(`julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl transfer_bo 12 20 5 30 1 tl_hyb`)
        end
    end
end
~~~

## Cell 10

~~~julia
base = pwd()
out  = joinpath(base, "Local-Q3_QAOA_GSM_CSM")
inst = joinpath(out, "instances_n12_inst20_16efd892.txt")
env  = ("JULIA_NWORKERS"=>"14", "QAOA_OUTDIR"=>out, "QAOA_INSTANCES"=>inst,
        "QAOA_ABL_BASELINE"=>"ckpt_n12_p5_bs1_zygote_hybrid300", "QAOA_TL_RESCALE"=>"mean",
        "QAOA_TL_SWEEP"=>"30", "QAOA_TL_NSWEEP"=>"2", "QAOA_TL_POLISH"=>"150")


withenv(env..., "QAOA_OMEGA_T"=>"15.7", "JULIA_LOG_FILE"=>joinpath(base, "hybrid_om15.log")) do
    cd(base) do
        run(`julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl gnn_batch_qaoa_weighted 12 5 20 8000 20 zygote 1 1.0 0 hybrid 300 5 nm`)
    end
end
~~~

## Cell 11

~~~julia
env15 = (env..., "QAOA_OMEGA_T"=>"15.7", "QAOA_ABL_BASELINE"=>"ckpt_n12_p5_bs1_zygote_hybrid300_om15.7")
envPP = ("QAOA_TL_SWEEP_PP"=>"6", "QAOA_TL_POLISH_PP"=>"30")

withenv(env15..., "QAOA_TL_CONDS"=>"cold_start") do
    cd(base) do
        run(`julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl transfer_bo 12 20 5 30 3 tl_hyb,tl_port,tl_portp,tl_ann,tl_mc,tl_mca`)
    end
end
~~~

## Cell 12

~~~julia
withenv(env15..., "QAOA_TL_CONDS"=>"gnn_warmstart") do
    cd(base) do
        run(`julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl transfer_bo 12 20 10 30 1 tl_hyb,tl_port,tl_portp,tl_ann,tl_mc,tl_mca`)
    end
end
~~~

## Cell 13

~~~julia
withenv(env15..., "QAOA_TL_INTERP"=>"tl_ann", "QAOA_TL_CONDS"=>"cold_start") do
    cd(base) do
        run(`julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl transfer_bo 12 20 10 30 1 tl_hyb,tl_port,tl_portp,tl_ann,tl_mc,tl_mca`)
    end
end
~~~

## Cell 14

~~~julia
withenv(env15..., "QAOA_TL_INTERP"=>"tl_ann", "QAOA_TL_CONDS"=>"cold_start") do
    cd(base) do
        run(`julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl transfer_bo 12 20 5 30 3 tl_hyb,tl_port,tl_portp,tl_ann,tl_mc,tl_mca`)
    end
end
~~~

## Cell 15

~~~julia
withenv(env15..., "QAOA_TL_INTERP"=>"tl_ann,tl_annx", "QAOA_TL_CONDS"=>"cold_start") do
    cd(base) do
        run(`julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl transfer_bo 12 20 5 30 3 tl_hyb,tl_port,tl_portp,tl_ann,tl_annx,tl_mc,tl_mca,tl_mcx`)
    end
end
~~~

## Cell 16

~~~julia
withenv(env15..., "QAOA_TL_INTERP"=>"tl_ann,tl_annx", "QAOA_TL_CONDS"=>"gnn_warmstart") do
    cd(base) do
        run(`julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl transfer_bo 12 20 10 30 1 tl_hyb,tl_port,tl_portp,tl_ann,tl_annx,tl_mc,tl_mca,tl_mcx`)
    end
end
~~~

## Cell 17

~~~julia
withenv(env15..., "QAOA_TL_INTERP"=>"tl_annx", "QAOA_TL_CONDS"=>"cold_start") do
    cd(base) do
        run(`julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl transfer_bo 12 20 20 30 1 tl_annx`)
    end
end
~~~

## Cell 18

~~~julia
base = pwd()
out = joinpath(base, "Local-Q3_QAOA_GSM_CSM")
inst = joinpath(out, "instances_n12_inst20_16efd892.txt")
env = ("JULIA_NWORKERS"=>"12", "QAOA_OUTDIR"=>out, "QAOA_INSTANCES"=>inst, "QAOA_ABL_BASELINE"=>"ckpt_n12_p5_bs1_zygote_hybrid300", "QAOA_TL_RESCALE"=>"mean", "QAOA_TL_SWEEP"=>"30", "QAOA_TL_NSWEEP"=>"2", "QAOA_TL_POLISH"=>"150")
env15 = (env..., "QAOA_OMEGA_T"=>"15.7", "QAOA_ABL_BASELINE"=>"ckpt_n12_p5_bs1_zygote_hybrid300_om15.7")

withenv(env15..., "QAOA_WS_MIXSIGN"=>"-1", "QAOA_WS_EPS"=>"0.2", "JULIA_LOG_FILE"=>joinpath(base, "hybrid_om15_egger.log")) do
cd(base) do
open("hybrid_om15_egger_console.log", "w") do io
run(pipeline(ignorestatus(`julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl gnn_batch_qaoa_weighted 12 5 20 8000 20 zygote 1 1.0 0 hybrid 300 5 nm`), stdout=io, stderr=io))
end
end
end
~~~

## Cell 19

~~~julia
base = pwd()
out = joinpath(base, "Local-Q3_QAOA_GSM_CSM")
inst = joinpath(out, "instances_n12_inst20_16efd892.txt")
env = ("JULIA_NWORKERS"=>"12", "QAOA_OUTDIR"=>out, "QAOA_INSTANCES"=>inst, "QAOA_ABL_BASELINE"=>"ckpt_n12_p5_bs1_zygote_hybrid300", "QAOA_TL_RESCALE"=>"mean", "QAOA_TL_SWEEP"=>"30", "QAOA_TL_NSWEEP"=>"2", "QAOA_TL_POLISH"=>"150")
env15 = (env..., "QAOA_OMEGA_T"=>"15.7", "QAOA_ABL_BASELINE"=>"ckpt_n12_p5_bs1_zygote_hybrid300_om15.7")

withenv(env15...) do
cd(base) do
open("noise_eval.log", "w") do io
run(pipeline(ignorestatus(`julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl noise_eval 12 20 300`), stdout=io, stderr=io))
end
end
end
~~~

## Cell 20

~~~julia
base  = pwd()
outC  = joinpath(base, "caseI_allpair")          # Case I 单独的输出目录，不要用 Local-Q3_QAOA_GSM_CSM
envC  = ("JULIA_NWORKERS" => "12", "QAOA_OUTDIR" => outC, "QAOA_OMEGA_T" => "2.0",
         "OPENBLAS_NUM_THREADS" => "1")

withenv(envC...) do
    cd(base) do
        run(pipeline(`caffeinate -i julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl`,
                     stdout="caseI_phase1.log", stderr="caseI_phase1.log"))
    end
end
~~~

## Cell 21

~~~julia
# 第 3 步：p=3、d=14.0 μm（Phase 1 网格里最好的点），与 Phase 1 的 BO 结果逐种子配对
for m in ("random", "neldermead", "spsa", "cobyla")
    withenv(envC...) do
        cd(base) do
            run(pipeline(`caffeinate -i julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl baseline $m 3 14.0 q3 8`,
                         stdout="caseI_baseline_$m.log", stderr="caseI_baseline_$m.log"))
        end
    end
end
~~~

## Cell 22

~~~julia
outM = joinpath(base, "caseI_allpair", "matched_budget")
envM = (envC..., "QAOA_OUTDIR" => outM, "QAOA_BASELINE_BUDGET" => "10500", "QAOA_BASELINE_FILL" => "1")
for m in ("random", "neldermead", "spsa", "cobyla")
    withenv(envM...) do
        cd(base) do
            runlog(`caffeinate -i julia --project=ChenQAOA src/bloqade/r3g_sge_integrated.jl baseline $m 3 14.0 q3 8`,
                   "caseI_baseline_matched_$m.log")
        end
    end
end
~~~

## Cell 23

~~~julia
cd(base) do
    run(`julia --project=ChenQAOA export_caseI.jl $outC`)
    run(`julia --project=ChenQAOA export_caseI.jl $outM`)
end
~~~
