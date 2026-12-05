{
  "targets": [
    {
      "target_name": "xenocodec",
      "sources": ["src/addon.c"],
      "include_dirs": ["xeno"],
      "cflags": ["-O3", "-mavx2", "-mbmi2", "-mfma"],
      "libraries": ["-lm"],
      "conditions": [
        ["OS=='win'", { "libraries": ["-static"] }]
      ],
      "msvs_settings": {
        "VCCLCompilerTool": {
          "AdditionalOptions": ["/arch:AVX2"]
        }
      }
    }
  ]
}
