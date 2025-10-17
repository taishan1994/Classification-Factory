import pkg_resources

# 佈~W佇º彉~@彜~I彃³襾A潚~D佌~E
packages = ['torch', 'transformers', "deepspeed", "accelerate", "peft", "numpy", "jinja2", "flash-attn", "datasets",
            "modelscope", "pydantic", "bitsandbytes"]

# 罎·住~V殾O个佌~E潚~D潉~H彜¬并彉~S位°
with open('requirements.txt', 'w') as f:
    for package in packages:
        try:
            version = pkg_resources.get_distribution(package).version
            print(f"{package}=={version}")
            f.write(f"{package}=={version}\n")
        except Exception as e:
            continue

