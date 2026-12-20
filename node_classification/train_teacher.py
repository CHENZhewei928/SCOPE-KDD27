"""Train a GNN teacher.

    python train_teacher.py --exp_setting tran --teacher SAGE --dataset cora --num_exp 10 --save_results
"""
import argparse
import numpy as np
import torch
import torch.optim as optim
from pathlib import Path
from models import Model
from dataloader import load_data
from utils import (
    get_logger,
    get_evaluator,
    set_seed,
    get_training_config,
    check_writable,
    graph_split,
)
from train_and_eval import run_transductive, run_inductive


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log_level", type=int, default=20)
    parser.add_argument("--console_log", action="store_true")
    parser.add_argument("--output_path", type=str, default="outputs")
    parser.add_argument("--num_exp", type=int, default=1)
    parser.add_argument("--exp_setting", type=str, default="tran", choices=["tran", "s-tran", "ind"],
                        help="tran: full graph; s-tran and ind: the same teacher, trained on the observed graph")
    parser.add_argument("--eval_interval", type=int, default=1)
    parser.add_argument("--save_results", action="store_true")

    parser.add_argument("--dataset", type=str, default="cora")
    parser.add_argument("--data_path", type=str, default="./data")
    parser.add_argument("--labelrate_train", type=int, default=20)
    parser.add_argument("--labelrate_val", type=int, default=30)

    parser.add_argument("--model_config_path", type=str, default=".conf.yaml")
    parser.add_argument("--teacher", type=str, default="SAGE")
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--dropout_ratio", type=float, default=0)
    parser.add_argument("--norm_type", type=str, default="none")

    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--fan_out", type=str, default="5,5")
    parser.add_argument("--num_workers", type=int, default=0)

    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    parser.add_argument("--max_epoch", type=int, default=200)
    parser.add_argument("--patience", type=int, default=50)

    parser.add_argument("--split_rate", type=float, default=0.2)
    return parser.parse_args()


def run(args):
    set_seed(args.seed)
    if torch.cuda.is_available() and args.device >= 0:
        device = torch.device("cuda:" + str(args.device))
    else:
        device = "cpu"

    if args.exp_setting == "tran":
        output_dir = Path.cwd().joinpath(
            args.output_path,
            "transductive",
            args.dataset,
            args.teacher,
            f"seed_{args.seed}",
        )
    else:
        output_dir = Path.cwd().joinpath(
            args.output_path,
            "inductive",
            f"split_rate_{args.split_rate}",
            args.dataset,
            args.teacher,
            f"seed_{args.seed}",
        )
    args.output_dir = output_dir

    check_writable(output_dir, overwrite=False)
    logger = get_logger(output_dir.joinpath("log"), args.console_log, args.log_level)
    logger.info(f"output_dir: {output_dir}")

    g, labels, idx_train, idx_val, idx_test = load_data(
        args.dataset,
        args.data_path,
        seed=args.seed,
        labelrate_train=args.labelrate_train,
        labelrate_val=args.labelrate_val,
    )
    logger.info(f"Total {g.number_of_nodes()} nodes.")
    logger.info(f"Total {g.number_of_edges()} edges.")

    feats = g.ndata["feat"]
    args.feat_dim = g.ndata["feat"].shape[1]
    args.label_dim = labels.int().max().item() + 1

    conf = {}
    if args.model_config_path is not None:
        conf = get_training_config(("tran" if args.exp_setting == "tran" else "ind") + args.model_config_path,
                                   args.teacher, args.dataset)
    conf = dict(args.__dict__, **conf)
    conf["device"] = device
    logger.info(f"conf: {conf}")

    model = Model(conf)
    optimizer = optim.Adam(
        model.parameters(), lr=conf["learning_rate"], weight_decay=conf["weight_decay"]
    )
    criterion = torch.nn.NLLLoss()
    evaluator = get_evaluator(conf["dataset"])

    loss_and_score = []
    if args.exp_setting == "tran":
        indices = (idx_train, idx_val, idx_test)

        out, score_val, score_test, emb_list = run_transductive(
            conf,
            model,
            g,
            feats,
            labels,
            indices,
            criterion,
            evaluator,
            optimizer,
            logger,
            loss_and_score,
        )
        score_lst = [score_test]

    else:
        indices = graph_split(idx_train, idx_val, idx_test, args.split_rate, args.seed)

        out, score_val, score_test_tran, score_test_ind, emb_list = run_inductive(
            conf,
            model,
            g,
            feats,
            labels,
            indices,
            criterion,
            evaluator,
            optimizer,
            logger,
            loss_and_score,
        )
        score_lst = [score_test_tran, score_test_ind]

    logger.info(
        f"num_layers: {conf['num_layers']}. hidden_dim: {conf['hidden_dim']}. dropout_ratio: {conf['dropout_ratio']}"
    )
    logger.info(f"# params {sum(p.numel() for p in model.parameters())}")

    if 'MLP' not in model.model_name:
        out_np = out.detach().cpu().numpy()
        np.savez(output_dir.joinpath("out"), out_np)

    if args.save_results:
        loss_and_score = np.array(loss_and_score)
        np.savez(output_dir.joinpath("loss_and_score"), loss_and_score)
        torch.save(model.state_dict(), output_dir.joinpath("model.pth"))

    return score_lst


def repeat_run(args):
    scores = []
    for seed in range(args.num_exp):
        args.seed = seed
        scores.append(run(args))
    scores_np = np.array(scores)
    return scores_np.mean(axis=0), scores_np.std(axis=0)


def main():
    args = get_args()
    if args.num_exp == 1:
        score = run(args)
        score_str = "".join([f"{s : .4f}\t" for s in score])

    elif args.num_exp > 1:
        score_mean, score_std = repeat_run(args)
        score_str = "".join(
            [f"{s : .4f}\t" for s in score_mean] + [f"{s : .4f}\t" for s in score_std]
        )

    with open(args.output_dir.parent.joinpath("exp_results"), "a+") as f:
        f.write(f"{score_str}\n")

    print(score_str)


if __name__ == "__main__":
    main()
