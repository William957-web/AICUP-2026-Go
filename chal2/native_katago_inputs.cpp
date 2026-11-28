#include <algorithm>
#include <cstdint>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>

#include "neuralnet/nninputs.h"

namespace {
std::once_flag initialized;
thread_local std::string last_error;
}

extern "C" __attribute__((visibility("default")))
const char* chal2_inputs_error() { return last_error.c_str(); }

extern "C" __attribute__((visibility("default")))
int chal2_inputs_v7(const uint16_t* moves, int length, int target, int handicap,
                    const int32_t* turns, int count, float* spatial, float* global,
                    uint8_t* legal, int64_t* actions) {
  try {
    last_error.clear();
    if (length <= 0 || count <= 0 || target < 0 || target > 1 || handicap < 0 || handicap > 1)
      throw std::invalid_argument("Invalid game or target");
    for (int i = 0; i < count; ++i)
      if (turns[i] < 0 || turns[i] >= length || (i && turns[i] <= turns[i-1]))
        throw std::invalid_argument("Selected turns must be increasing and inside the game");
    std::call_once(initialized, [] { Board::initHash(); });
    Board board(19, 19);
    Rules rules = Rules::parseRulesWithoutKomi("japanese", handicap == 0 ? 6.5f : 0.0f);
    BoardHistory history(board, P_BLACK, rules, 0, false);
    MiscNNInputParams params;
    params.symmetry = 0;
    Player next = P_BLACK;
    int selected = 0;
    for (int turn = 0; turn < length; ++turn) {
      const int colour = moves[turn] >> 15;
      const int point = moves[turn] & 0x7fff;
      const Player pla = colour == 0 ? P_BLACK : P_WHITE;
      if (point > 361 || pla != next)
        throw std::invalid_argument("Invalid or nonalternating packed history");
      const Loc loc = point == 361 ? Board::PASS_LOC :
        Location::getLoc(point / 19, 18 - point % 19, 19);
      if (!board.isLegal(loc, pla, false))
        throw std::invalid_argument("Illegal Japanese move");
      if (turn == turns[selected]) {
        if (colour != target || point == 361)
          throw std::invalid_argument("Selected turn is not a non-pass target move");
        NNInputs::fillRowV7(board, history, pla, params, 19, 19, false,
                           spatial + selected * 22 * 361, global + selected * 19);
        for (int pos = 0; pos < 361; ++pos) {
          const Loc candidate = Location::getLoc(pos % 19, pos / 19, 19);
          legal[selected * 362 + pos] = board.isLegal(candidate, pla, false);
        }
        legal[selected * 362 + 361] = 1;
        actions[selected] = NNPos::locToPos(loc, 19, 19, 19);
        if (++selected == count) return count;
      }
      history.makeBoardMoveAssumeLegal(board, loc, pla, nullptr, true);
      next = getOpp(pla);
    }
    throw std::runtime_error("Selected turns not reached");
  } catch (const std::exception& error) {
    last_error = error.what();
    return -1;
  } catch (...) {
    last_error = "Unknown native input error";
    return -2;
  }
}
