variable "ARTEX_REVISION" { default = "becc47a58fa8859274a9fcd5cd9e599173f5445b" }
variable "IMAGE" { default = "artex-runpod:local" }
variable "BASE_IMAGE" { default = "vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1" }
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
