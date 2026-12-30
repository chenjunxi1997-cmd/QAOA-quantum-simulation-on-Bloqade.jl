# Contributing

[中文指南](#中文指南) · [Source index](src/README.md) · [Compare branches](https://github.com/chenjunxi1997-cmd/QAOA-quantum-simulation-on-Bloqade.jl/compare)

Pull requests are welcome for the Julia, Python and C++ source, tests and documentation. The [integrated Julia solver](src/bloqade/r3g_sge_integrated.jl) is stored under `src/bloqade/`. Edit that file for changes to the main solver.

## Propose a change

1. **With write access**, create a branch from the latest `main` in this repository. **Without write access**, [fork the repository](https://github.com/chenjunxi1997-cmd/QAOA-quantum-simulation-on-Bloqade.jl/fork) and create a branch in your fork.
2. Edit the source and add a focused test if behavior changes. For a small change, open the file on GitHub, click the pencil and choose a new branch when saving.
3. On [Compare changes](https://github.com/chenjunxi1997-cmd/QAOA-quantum-simulation-on-Bloqade.jl/compare), set the base to `chenjunxi1997-cmd/QAOA-quantum-simulation-on-Bloqade.jl:main`. Choose your branch as the compare branch. For a fork, select **compare across forks** and choose your fork as the head repository.
4. Review the diff, choose **Create pull request**, and describe what you tested. If a number changes, include the old and new values, the input or seed, and the normalization.

With a local clone, use a short branch name and stage only the intended files. For example, from a current checkout of main, use the following sequence.

~~~bash
git switch -c fix/segment-test
# Edit the file and run the relevant checks.
git add tests/segments.jl
git diff --cached
git commit -m "Cover a pulse boundary case"
git push -u origin fix/segment-test
~~~

For a fork, `origin` should point to your fork. A pull request proposes a change for review. Only maintainers with the appropriate permission can merge it.

## Checks

| Change | Suggested check from the repository root |
| --- | --- |
| Propagation, pulses or objectives | `julia --project=ChenQAOA tests/segments.jl` |
| Statistical calculations | `python reproduce.py analysis` |
| Plotting | `python reproduce.py figures` |
| Archived data and file integrity | `python reproduce.py verify` |

See the [installation instructions](README.md#reproduce-the-current-analysis) and [Julia tests](README.md#julia-regression-tests). Include the commands and results in the PR. If a check depends on unavailable hardware or archived inputs, say which part remains untested.

The release manifest covers code as well as data. A source change can therefore cause a digest mismatch before the manifest is updated. Identify any intentional changes to tracked inputs. Maintainers can refresh the relevant checksums after review. Keep unrelated numerical data, machine-specific paths, serialized checkpoints and local logs out of the diff.

## 中文指南

- **仓库所有者或有写入权限的合作者**可以从最新的 `main` 创建分支，修改后推送到自己的分支。
- **其他贡献者**可以先点击 [Fork](https://github.com/chenjunxi1997-cmd/QAOA-quantum-simulation-on-Bloqade.jl/fork)，在自己的副本中新建分支并提交修改。
- 打开[分支比较页](https://github.com/chenjunxi1997-cmd/QAOA-quantum-simulation-on-Bloqade.jl/compare)，将目标仓库设为本仓库，目标分支选 `main`。来自 Fork 的修改要选 **compare across forks**，再选择自己的仓库和分支。
- 查看差异后点击 **Create pull request**。说明修改内容、验证命令和结果。如果改动影响论文数值，请写明样本、随机种子、归一化口径和前后差异。可用中文或英文填写。

[Julia 主程序](src/bloqade/r3g_sge_integrated.jl) · [全部源码](src/) · [中文复现指南](docs/GUIDE_zh.md)
