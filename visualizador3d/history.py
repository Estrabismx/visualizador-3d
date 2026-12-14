"""Historial de cambios para deshacer y rehacer (sin GUI)."""

from __future__ import annotations


class History:
    """Lista de estados con una posición actual.

    Los estados son valores comparables que no se modifican después de
    guardarlos; quien usa el historial los crea y los vuelve a aplicar.
    """

    def __init__(self, state, limit: int = 100):
        self._states = [state]
        self._index = 0
        self._limit = limit

    @property
    def can_undo(self) -> bool:
        return self._index > 0

    @property
    def can_redo(self) -> bool:
        return self._index < len(self._states) - 1

    def commit(self, state) -> bool:
        """Guarda ``state`` si difiere del actual y descarta lo que se podía
        rehacer. Devuelve si hubo un cambio."""
        if state == self._states[self._index]:
            return False
        del self._states[self._index + 1:]
        self._states.append(state)
        del self._states[:-(self._limit + 1)]
        self._index = len(self._states) - 1
        return True

    def undo(self):
        """Retrocede un paso y devuelve ese estado (None si no hay más)."""
        if not self.can_undo:
            return None
        self._index -= 1
        return self._states[self._index]

    def redo(self):
        """Avanza un paso y devuelve ese estado (None si no hay más)."""
        if not self.can_redo:
            return None
        self._index += 1
        return self._states[self._index]
