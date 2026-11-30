variable "ARTEX_REVISION" { default = "becc47a58fa8859274a9fcd5cd9e599173f5445b" }
variable "IMAGE" { default = "artex-runpod:local" }
variable "BASE_IMAGE" { default = "vllm/vllm-openai:nightly@sha256:8e6e3752946ff2dde451b313cbaec2ea8e7b52221b21bfbcf53fb68dd4f4c42e" }
variable "INSTALL_INFERENCE" { default = "1" }

group "default" { targets = ["artex-runpod"] }
target "upstream" {
  context = "https://github.com/BaaRai/ARTEX.git#${ARTEX_REVISION}"
  target = "build"
  args = { ARTEX_REVISION = ARTEX_REVISION, ARTEX_VERSION = "runpod-${ARTEX_REVISION}" }
  platforms = ["linux/amd64"]
}
target "artex-runpod" {
  context = "."
  contexts = {
    artex-build = "target:upstream"
    artex-source = "https://github.com/BaaRai/ARTEX.git#${ARTEX_REVISION}"
  }
  args = { BASE_IMAGE = BASE_IMAGE, INSTALL_INFERENCE = INSTALL_INFERENCE, ARTEX_REVISION = ARTEX_REVISION }
  tags = [IMAGE]
  platforms = ["linux/amd64"]
}
