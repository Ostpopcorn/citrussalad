from .base_libsvm import SvmDataSampler


class Mushrooms(SvmDataSampler):
    _number_of_features = 112

    def __init__(self, number_of_agents: int, non_idd_factor: float = 0, *,
                 load: bool = True) -> None:
        SvmDataSampler.__init__(self,
                                number_of_agents=number_of_agents,
                                filename="mushrooms",
                                non_iid_factor=non_idd_factor,
                                load=load,
                                url_train="https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/mushrooms")

    def label_adjustment(self, labels):
        labels = SvmDataSampler.label_adjustment(self, labels)
        return labels-1

    def data_adjustment(self, data):
        data = SvmDataSampler.data_adjustment(self, data)
        return data


class Phishing(SvmDataSampler):
    _number_of_features = 68

    def __init__(self, number_of_agents: int, non_idd_factor: float = 0, *,
                 load: bool = True) -> None:
        SvmDataSampler.__init__(self,
                                number_of_agents=number_of_agents,
                                filename="phishing",
                                non_iid_factor=non_idd_factor,
                                load=load,
                                url_train="https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/phishing")

    def label_adjustment(self, labels):
        labels = SvmDataSampler.label_adjustment(self, labels)
        return labels

    def data_adjustment(self, data):
        data = SvmDataSampler.data_adjustment(self, data)
        return data


class a9a(SvmDataSampler):
    # a9a.t has no feature 123, which one training row has.
    _number_of_features = 123

    def __init__(self, number_of_agents: int, non_idd_factor: float = 0, *,
                 load: bool = True) -> None:
        SvmDataSampler.__init__(self,
                                number_of_agents=number_of_agents,
                                filename="a9a",
                                non_iid_factor=non_idd_factor,
                                load=load,
                                url_train="https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/a9a",
                                url_test="https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/a9a.t")

    def label_adjustment(self, labels):
        labels = SvmDataSampler.label_adjustment(self, labels)
        return (labels+1)//2

    def data_adjustment(self, data):
        data = SvmDataSampler.data_adjustment(self, data)
        return data


class w8a(SvmDataSampler):
    _number_of_features = 300

    def __init__(self, number_of_agents: int, non_idd_factor: float = 0, *,
                 load: bool = True) -> None:
        SvmDataSampler.__init__(self,
                                number_of_agents=number_of_agents,
                                filename="w8a",
                                non_iid_factor=non_idd_factor,
                                load=load,
                                url_train="https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/w8a",
                                url_test="https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/w8a.t")

    def label_adjustment(self, labels):
        labels = SvmDataSampler.label_adjustment(self, labels)
        return (labels+1)//2

    def data_adjustment(self, data):
        data = SvmDataSampler.data_adjustment(self, data)
        return data

class Epsilon(SvmDataSampler):
    def __init__(self, number_of_agents: int, non_idd_factor: float = 0, *,
                 load: bool = True) -> None:
        SvmDataSampler.__init__(self,
                                number_of_agents=number_of_agents,
                                filename="epsilon",
                                non_iid_factor=non_idd_factor,
                                load=load,
                                url_train="https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/epsilon_normalized.bz2",
                                url_test="https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/epsilon_normalized.t.bz2")

    def label_adjustment(self, labels):
        labels = SvmDataSampler.label_adjustment(self, labels)
        return labels
        return (labels+1)//2

    def data_adjustment(self, data):
        data = SvmDataSampler.data_adjustment(self, data)
        return data

class RCV1(SvmDataSampler):
    def __init__(self, number_of_agents: int, non_idd_factor: float = 0, *,
                 load: bool = True) -> None:
        SvmDataSampler.__init__(self,
                                number_of_agents=number_of_agents,
                                filename="rcv1",
                                non_iid_factor=non_idd_factor,
                                load=load,
                                url_train="https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/rcv1_train.binary.bz2",
                                #url_test="https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/rcv1_test.binary.bz2"
                                )

    def label_adjustment(self, labels):
        labels = SvmDataSampler.label_adjustment(self, labels)
        return (labels+1)//2

    def data_adjustment(self, data):
        data = SvmDataSampler.data_adjustment(self, data)
        return data

if __name__ == "__main__":
    Mushrooms(10).get_train_datasets()
    Phishing(10).get_train_datasets()
    a9a(10).get_train_datasets()
    w8a(10).get_train_datasets()
