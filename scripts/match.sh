#!/usr/bin/env bash
# Usage: match.sh <new-bin> <base-bin> [mode] [concurrency] [extra fastchess args...]
#   mode: gain (SPRT 0..3), nonreg (SPRT -3..1), fixed (N games, set GAMES), default gain
#   env: TC (default 8+0.08), BOOK (uho|8moves, default uho), HASH (16), THREADS (1),
#        NEW_OPTS / BASE_OPTS (extra "option.X=Y" pairs), GAMES (fixed mode, default 2000)
set -euo pipefail
NEW=$1; BASE=$2; MODE=${3:-gain}; CONC=${4:-8}; shift $(( $# < 4 ? $# : 4 ))
FC=${FASTCHESS:-$HOME/chess/fastchess/fastchess}
TC=${TC:-8+0.08}; HASH=${HASH:-16}; THREADS=${THREADS:-1}
case ${BOOK:-uho} in
  uho) OPEN="file=$HOME/chess/books/UHO_Lichess_4852_v1.epd format=epd order=random";;
  8moves) OPEN="file=$HOME/chess/books/8moves_v3.pgn format=pgn order=random";;
esac
case $MODE in
  gain) STOP="-sprt elo0=0 elo1=3 alpha=0.05 beta=0.05 model=normalized -rounds 100000";;
  nonreg) STOP="-sprt elo0=-3 elo1=1 alpha=0.05 beta=0.05 model=normalized -rounds 100000";;
  fixed) STOP="-rounds $(( ${GAMES:-2000} / 2 ))";;
esac
mkdir -p $HOME/chess/pgn
TAG=$(basename $NEW)-vs-$(basename $BASE)-$(date +%m%d-%H%M%S)
exec $FC -engine cmd=$NEW name=$(basename $NEW) ${NEW_OPTS:-} -engine cmd=$BASE name=$(basename $BASE) ${BASE_OPTS:-} \
  -each tc=$TC option.Hash=$HASH option.Threads=$THREADS \
  -openings $OPEN -repeat -games 2 $STOP -concurrency $CONC -recover \
  -pgnout file=$HOME/chess/pgn/$TAG.pgn -ratinginterval 50 "$@"
