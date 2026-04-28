import timm
import config

def get_model():
    model = timm.create_model(
        'efficientnet_b0',
        pretrained=True,
        num_classes=config.NUM_CLASSES
    )
    model = model.to(config.DEVICE)
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params — Total: {total:,} | Trainable: {trainable:,}")
    return model