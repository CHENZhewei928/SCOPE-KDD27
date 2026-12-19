"""Distill a GNN teacher into an MLP student (GLNN, low-rank, SCOPE-diag, SCOPE).

    python train_student.py --exp_setting tran --dataset cora --num_exp 10 --scope --scope_rank 8
"""
import argparse
import numpy as np
import torch
import torch.optim as optim
from pathlib import Path
from models import Model
from dataloader import load_data, load_out_t, load_struct_fp, compute_struct_fp_observed
from utils import (
    get_logger,
    get_evaluator,
    set_seed,
    get_training_config,
    check_writable,
    check_readable,
    graph_split,
)
from train_and_eval import distill_run_transductive, distill_run_inductive


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log_level", type=int, default=20)
    parser.add_argument("--console_log", action="store_true")
    parser.add_argument("--output_path", type=str, default="outputs")
    parser.add_argument("--num_exp", type=int, default=1)
    parser.add_argument("--exp_setting", type=str, default="tran", choices=["tran", "s-tran", "ind"],
                        help="tran: transductive; s-tran: held-out test nodes, fingerprint on the full graph; "
                             "ind: held-out test nodes, fingerprint on the observed graph")
    parser.add_argument("--eval_interval", type=int, default=1)
    parser.add_argument("--save_results", action="store_true")

    parser.add_argument("--dataset", type=str, default="cora")
    parser.add_argument("--data_path", type=str, default="./data")
    parser.add_argument("--labelrate_train", type=int, default=20)
    parser.add_argument("--labelrate_val", type=int, default=30)

    parser.add_argument("--model_config_path", type=str, default=".conf.yaml")
    parser.add_argument("--teacher", type=str, default="SAGE")
    parser.add_argument("--student", type=str, default="MLP")
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--dropout_ratio", type=float, default=None)
    parser.add_argument("--norm_type", type=str, default="none")
    parser.add_argument("--batch_size", type=int, default=512)

    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    parser.add_argument("--max_epoch", type=int, default=200)
    parser.add_argument("--patience", type=int, default=50)

    parser.add_argument("--split_rate", type=float, default=0.2)
    parser.add_argument("--lamb", type=float, default=1)
    parser.add_argument("--out_t_path", type=str, default="outputs")

    parser.add_argument("--low_rank", action="store_true")
    parser.add_argument("--low_rank_r", type=int, default=64)
    parser.add_argument("--scope_diag", action="store_true")
    parser.add_argument("--gen_hidden", type=int, default=32)
    parser.add_argument("--scope", action="store_true")
    parser.add_argument("--scope_rank", type=int, default=8)
    parser.add_argument("--struct_concat", action="store_true")
    parser.add_argument("--z_encoding", type=str, default="degpr", choices=["degpr", "lappe", "hks", "rwse", "deepwalk"])
    parser.add_argument("--z_spec_dim", type=int, default=0)
    parser.add_argument("--concat_z2", type=str, default="", choices=["", "degpr", "lappe", "hks", "rwse", "deepwalk"],
                        help="a second fingerprint, appended to the node features")
    parser.add_argument("--z2_spec_dim", type=int, default=0)
    args = parser.parse_args()
    arm = args.scope_diag or args.scope or args.struct_concat
    if args.concat_z2 and not arm:
        parser.error("--concat_z2 needs --scope, --scope_diag or --struct_concat")
    if args.exp_setting == "ind":
        for flag, kind in (("--z_encoding", args.z_encoding if arm else ""), ("--concat_z2", args.concat_z2)):
            if kind not in ("", "degpr", "deepwalk"):
                parser.error(f"--exp_setting ind computes fingerprints on the observed graph, which is implemented "
                             f"for degpr and deepwalk (got {flag} {kind}); use s-tran instead")
    return args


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
            f"{args.teacher}_{args.student}",
            f"seed_{args.seed}",
        )
        out_t_dir = Path.cwd().joinpath(
            args.out_t_path,
            "transductive",
            args.dataset,
            args.teacher,
            f"seed_{args.seed}",
        )
    else:
        # s-tran and ind use the same teacher, trained on the observed graph
        output_dir = Path.cwd().joinpath(
            args.output_path,
            "s-transductive" if args.exp_setting == "s-tran" else "inductive",
            f"split_rate_{args.split_rate}",
            args.dataset,
            f"{args.teacher}_{args.student}",
            f"seed_{args.seed}",
        )
        out_t_dir = Path.cwd().joinpath(
            args.out_t_path,
            "inductive",
            f"split_rate_{args.split_rate}",
            args.dataset,
            args.teacher,
            f"seed_{args.seed}",
        )
    args.output_dir = output_dir

    check_writable(output_dir, overwrite=False)
    check_readable(out_t_dir)

    logger = get_logger(output_dir.joinpath("log"), args.console_log, args.log_level)
    logger.info(f"output_dir: {output_dir}")
    logger.info(f"out_t_dir: {out_t_dir}")

    g, labels, idx_train, idx_val, idx_test = load_data(
        args.dataset,
        args.data_path,
        seed=args.seed,
        labelrate_train=args.labelrate_train,
        labelrate_val=args.labelrate_val,
    )
    logger.info(f"Total {g.number_of_nodes()} nodes.")
    logger.info(f"Total {g.number_of_edges()} edges.")

    g = g.to(device)
    feats = g.ndata["feat"]
    args.feat_dim = g.ndata["feat"].shape[1]
    args.label_dim = labels.int().max().item() + 1

    conf = {}
    if args.model_config_path is not None:
        conf = get_training_config(("tran" if args.exp_setting == "tran" else "ind") + args.model_config_path,
                                   args.student, args.dataset)
    conf = dict(args.__dict__, **conf)
    conf["device"] = device
    if args.dropout_ratio is not None:
        conf["dropout_ratio"] = args.dropout_ratio
    logger.info(f"conf: {conf}")

    if args.learning_rate == 0.01 and 'learning_rate' in conf:
        args.learning_rate = conf['learning_rate']
    if args.weight_decay == 0.0005 and 'weight_decay' in conf:
        args.weight_decay = conf['weight_decay']

    if args.exp_setting == "tran":
        idx_l = idx_train
        idx_t = torch.cat([idx_train, idx_val, idx_test])
        distill_indices = (idx_l, idx_t, idx_val, idx_test)
    else:
        obs_idx_train, obs_idx_val, obs_idx_test, idx_obs, idx_test_ind = graph_split(
            idx_train, idx_val, idx_test, args.split_rate, args.seed
        )
        obs_idx_l = obs_idx_train
        obs_idx_t = torch.cat([obs_idx_train, obs_idx_val, obs_idx_test])
        distill_indices = (obs_idx_l, obs_idx_t, obs_idx_val, obs_idx_test, idx_obs, idx_test_ind)

    def fingerprint(kind, dim):
        if args.exp_setting == "ind":
            z = torch.from_numpy(compute_struct_fp_observed(g, idx_obs, idx_test_ind, kind=kind, spec_dim=(dim or None)))
        else:
            z = load_struct_fp(args.dataset, Path.cwd().joinpath("outputs", "struct_fp"), g=g,
                               kind=kind, spec_dim=(dim or None))
        return z.to(device)

    position_dim = 0
    z_node = None
    if args.scope_diag or args.scope or args.struct_concat:
        z_node = fingerprint(args.z_encoding, args.z_spec_dim)
        if args.struct_concat:
            feats = torch.cat([feats, z_node], dim=1)
            position_dim += int(z_node.shape[1])
            z_node = None
        else:
            conf["z_dim"] = int(z_node.shape[1])
    if args.concat_z2:
        z2 = fingerprint(args.concat_z2, args.z2_spec_dim)
        feats = torch.cat([feats, z2], dim=1)
        position_dim += int(z2.shape[1])

    model = Model(conf, position_dim)
    optimizer = optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    criterion_l = torch.nn.NLLLoss()
    criterion_t = torch.nn.KLDivLoss(reduction="batchmean", log_target=True)
    evaluator = get_evaluator(conf["dataset"])

    out_t = load_out_t(out_t_dir)
    logger.info(
        f"teacher score on train data: {evaluator(out_t[idx_train], labels[idx_train])}"
    )
    logger.info(
        f"teacher score on val data: {evaluator(out_t[idx_val], labels[idx_val])}"
    )
    logger.info(
        f"teacher score on test data: {evaluator(out_t[idx_test], labels[idx_test])}"
    )

    loss_and_score = []
    if args.exp_setting == "tran":
        out, score_val, score_test = distill_run_transductive(
            conf,
            model,
            feats,
            labels,
            out_t,
            distill_indices,
            criterion_l,
            criterion_t,
            evaluator,
            optimizer,
            logger,
            loss_and_score,
            z_node,
        )
        score_lst = [score_test]
    else:
        out, score_val, score_test_tran, score_test_ind = distill_run_inductive(
            conf,
            model,
            feats,
            labels,
            out_t,
            distill_indices,
            criterion_l,
            criterion_t,
            evaluator,
            optimizer,
            logger,
            loss_and_score,
            z_node,
        )
        score_lst = [score_test_tran, score_test_ind]

    logger.info(
        f"num_layers: {conf['num_layers']}. hidden_dim: {conf['hidden_dim']}. dropout_ratio: {conf['dropout_ratio']}"
    )
    logger.info(f"# params {sum(p.numel() for p in model.parameters())}")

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
