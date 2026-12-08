"""Map elements and their associated observations.

Adapted from VectorMapMerge (80897e6).
"""

from copy import deepcopy
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
from typing_extensions import Self

from .labels import Label2Name, Name2Label


class Element(object):
    """The base class for every HDMap element."""

    def __init__(self, cfg, data: np.ndarray, label: int, geom_type: str = "polyline") -> None:
        self.cfg = cfg
        self.parameters: Dict[str, Any] = {}
        self.label = label
        self.name: str = Label2Name[self.label]
        self.idx: int = -1
        self.fit_uuid = None
        self.geom_type = geom_type
        self.points: np.ndarray = data  # N x 3
        self.dim = data.shape[1]
        self.observations: List[np.ndarray] = [data]

    def need_fitting(self):
        if len(self.observations) == 0:
            self.fit_uuid = None
            return False
        uuid = sum([obs[0, 0] for obs in self.observations])
        if self.fit_uuid is not None and abs(uuid - self.fit_uuid) < 0.1:
            return False
        self.fit_uuid = uuid
        return True

    def set_points(self, points: np.ndarray) -> None:
        self.points = points

    def add_observations(self, observations: List[np.ndarray]) -> None:
        self.observations.extend(observations)

    def transform(
        self,
        transformation_matrix: Optional[np.ndarray] = None,
        rotation_matrix: Optional[np.ndarray] = None,
        translation: Optional[np.ndarray] = None,
    ) -> Self:
        if transformation_matrix is not None:
            rotation_matrix = (
                transformation_matrix[:3, :3]
                if self.dim == 3
                else transformation_matrix[:2, :2]
            )
            translation = (
                transformation_matrix[:3, [3]]
                if self.dim == 3
                else transformation_matrix[:2, [3]]
            )
        elif rotation_matrix is not None and translation is not None:
            pass
        else:
            return self.copy()

        new = self.copy()
        new.points = np.matmul(rotation_matrix, new.points.T).T + translation.T
        for i in range(len(self.observations)):
            new.observations[i] = (
                np.matmul(rotation_matrix, new.observations[i].T).T + translation.T
            )

        return new

    def copy(self) -> Self:
        return deepcopy(self)

    def __setattr__(self, __name: str, __value: Any) -> None:
        if "parameters" in self.__dict__:
            self.parameters[__name] = __value
        else:
            super().__setattr__(__name, __value)

    def __getattr__(self, name: str) -> Any:
        if "parameters" in self.__dict__:
            parameters = self.__dict__["parameters"]
            if name in parameters:
                return parameters[name]
        return super().__getattribute__(name)


class LocalMap:

    def __init__(self, cfg, data: Dict[str, List[np.ndarray]] | None = None) -> None:
        self.elements: Dict[int, Dict[int, Element]] = {}
        self.elem_max_idx: Dict[int, int] = {}

        for name, points_list in (data or {}).items():
            label = Name2Label[name]
            self.elements[label] = {}
            self.elem_max_idx[label] = -1
            for points in points_list:
                element = Element(cfg, points, label)
                self.add_element(element)

    def add_element(self, element: Element) -> None:
        label = element.label
        if label in self.elements.keys():
            if label not in self.elem_max_idx:
                self.elem_max_idx[label] = -1
            self.elem_max_idx[label] += 1
            element.idx = self.elem_max_idx[label]
            self.elements[label][element.idx] = element.copy()
        else:
            element.idx = self.elem_max_idx[label] = 0
            self.elements[label] = {0: element.copy()}

    def iter_elements(self) -> Iterator[Tuple[int, int, Element]]:
        for label, elems in self.elements.items():
            for idx, elem in elems.items():
                yield label, idx, elem

    def remove_element(self, label, idx):
        self.elements[label].pop(idx)

    def transform(
        self,
        transformation_matrix: Optional[np.ndarray] = None,
        rotation_matrix: Optional[np.ndarray] = None,
        translation: Optional[np.ndarray] = None,
    ) -> Self:
        if transformation_matrix is not None:
            rotation_matrix = transformation_matrix[:3, :3]
            translation = transformation_matrix[:3, [3]]

        new = self.copy()
        for label, lelements in self.elements.items():
            for idx, lelement in lelements.items():
                new.elements[label][idx] = lelement.transform(
                    transformation_matrix, rotation_matrix, translation
                )
        return new

    def copy(self) -> Self:
        return deepcopy(self)
