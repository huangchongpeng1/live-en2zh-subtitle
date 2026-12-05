# GitHub 上传代码与发布 Release 操作指南

本文档记录了如何将本项目（或任意新本地项目）手动上传到 GitHub，以及后续版本更新与生成 Release 的标准流程。

- **GitHub 仓库地址**：https://github.com/huangchongpeng1/live-en2zh-subtitle
- **Release 页面**：https://github.com/huangchongpeng1/live-en2zh-subtitle/releases
- **本地项目路径**：`C:\Users\hcp\.gemini\antigravity\scratch\live-en2zh-subtitle`

---

## 一、日常修改代码后：手动提交并推送

在 PowerShell 中进入项目目录，按顺序执行：

```powershell
cd C:\Users\hcp\.gemini\antigravity\scratch\live-en2zh-subtitle

# 1. 查看改了哪些文件（确认没有把 config.json、API Key 或 .venv 加进去）
git status

# 2. 运行单元测试确保改动没破坏功能
.\.venv\Scripts\python.exe -m pytest -v

# 3. 暂存并提交
git add .
git commit -m "feat: 写清楚本次改了什么"

# 4. 推送到 GitHub main 分支
git push
```

---

## 二、发布新版本 Release（例如 `v0.2.0`）

### 方式 A：命令行一键发布（推荐，本机已装好 `gh` CLI）

```powershell
cd C:\Users\hcp\.gemini\antigravity\scratch\live-en2zh-subtitle

# 1. 确保最新代码已提交并推送
git push

# 2. 打附注版本标签并推送标签
git tag -a v0.2.0 -m "Release v0.2.0"
git push origin v0.2.0

# 3. 从标签打包纯净的 Windows 压缩包（自动排除 .git、.venv、config.json）
New-Item -ItemType Directory -Force dist | Out-Null
git archive --format=zip --prefix=live-en2zh-subtitle-v0.2.0/ -o dist/live-en2zh-subtitle-v0.2.0-windows.zip v0.2.0

# 4. 创建 GitHub Release 并附带压缩包（自动根据 commit 生成更新说明）
gh release create v0.2.0 dist/live-en2zh-subtitle-v0.2.0-windows.zip --title "v0.2.0" --generate-notes
```

> 如果想手写中文更新说明，可以把说明写进一个 Markdown 文件（如 `notes.md`），再把 `--generate-notes` 换成 `--notes-file notes.md`：
> ```powershell
> gh release create v0.2.0 dist/live-en2zh-subtitle-v0.2.0-windows.zip --title "v0.2.0" --notes-file notes.md
> ```

### 方式 B：GitHub 网页端发布
1. 先按上面第 1~3 步把代码、tag 推上去并打好 `dist/live-en2zh-subtitle-v0.2.0-windows.zip`。
2. 打开仓库页面，点击右侧 **Releases** → **Draft a new release**。
3. 在 **Choose a tag** 中选择刚推上去的 `v0.2.0`，填好标题和更新说明。
4. 把 `dist/` 下打包好的 `.zip` 文件拖到下方附件区域，点击 **Publish release**。

---

## 三、以后新建一个全新本地项目上传到 GitHub

在那个新项目文件夹里打开 PowerShell：

```powershell
# 1. 初始化仓库并做第一次提交（记得先写好 .gitignore 排除虚拟环境和密钥）
git init
git branch -M main
git add .
git commit -m "chore: initial commit"

# 2. 创建公开仓库并一键推送（如需私有仓库，把 --public 改成 --private）
gh repo create 你的仓库名 --public --source=. --remote=origin --push
```

---

## 四、常见问题与安全检查清单

1. **检查不会泄露隐私 / API Key**：
   - 上传前可运行 `git ls-files` 确认跟踪列表里**没有** `config.json`、`.env`、`.venv/`、`dist/`。
2. **检查 `gh` 登录状态（换电脑或凭据过期时）**：
   ```powershell
   gh auth status
   # 如果提示未登录，重新运行一次浏览器授权：
   gh auth login --hostname github.com --git-protocol https --web
   gh auth setup-git
   ```
3. **如果新开的终端提示找不到 `gh` 命令**：
   - 关闭旧 PowerShell 重新打开一个新终端（让新安装的 PATH 生效），或直接用完整路径 `& "C:\Program Files\GitHub CLI\gh.exe"`。
4. **打错 tag 怎么删掉重打**：
   ```powershell
   git tag -d v0.2.0
   git push origin :refs/tags/v0.2.0
   ```
