from tab_transformer_pytorch import FTTransformer

def build_model(config: dict) -> FTTransformer:
    """
    根据配置字典构建并返回一个FT-Transformer模型。

    Args:
        config (dict): 包含模型参数的字典。

    Returns:
        FTTransformer: 实例化的FT-Transformer模型。
    """
    model = FTTransformer(
        categories=config['categories'],
        num_continuous=config['num_continuous'],
        dim=config['dim'],
        dim_out=config['dim_out'],
        depth=config['depth'],
        heads=config['heads'],
        attn_dropout=config['attn_dropout'],
        ff_dropout=config['ff_dropout']
    )
    return model
